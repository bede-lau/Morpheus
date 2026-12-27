"""Opt-in live OpenAI browser test. The UI and training server must be running."""
import argparse
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from vision_fixtures import choose_menu_option

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:5197")
parser.add_argument("--chrome")
parser.add_argument("--kitchen", action="store_true", help="Exercise the mapped kitchen and automatic live run")
parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser"))
parser.add_argument("--robots", nargs="+", default=["stretch","go2","g1"])
args = parser.parse_args()
if args.kitchen:
    args.out=args.out/"kitchen"
train_button="Train and watch" if args.kitchen else "Train in simulation"
args.out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=args.chrome, args=(["--use-angle=metal","--enable-gpu"] if args.kitchen and sys.platform=="darwin" else ["--enable-unsafe-swiftshader"]))
    page = browser.new_page(viewport={"width":1360,"height":850})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    page.goto(args.url + "/?view=train" + ("&room=kitchen" if args.kitchen else ""), wait_until="domcontentloaded")
    page.set_default_timeout(35000)

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def shot(name):
        page.screenshot(path=str(args.out / (name+".png")), timeout=30000)

    for robot in args.robots:
        choose_menu_option(page,"#robot",robot)
        page.locator("canvas[data-kitchen=ready]" if args.kitchen else "canvas").wait_for()
        if args.kitchen:
            assert page.locator(".room-items button").count()==4
            for target in ["cup","sink","plate","bowl"]:
                page.locator(".room-items button",has_text=target).click()
            click("Reset view")
        page.wait_for_timeout(1200)
        shot(robot+"-preview")
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        shot(robot+"-mobile")
        page.set_viewport_size({"width":1360,"height":850})
        field = page.locator("#task")
        original = field.input_value()
        field.fill("x"*4097)
        assert len(field.input_value()) == 4097 and page.get_by_role("button", name=train_button).is_disabled()
        prompt = original if args.kitchen else ("For this home simulation, please follow the order below. The exercise is about accuracy and steady stops. "
                  "Keep the same object throughout the entire demonstration. I will be watching the marked area closely. "
                  "Please follow all instructions, including the final one, in sequence. " + original)
        field.fill(prompt)
        assert args.kitchen or len(prompt)>300
        click(train_button)
        try:
            if args.kitchen:
                page.get_by_role("button",name="Pause",exact=True).or_(
                    page.locator("h2",has_text="Run failed")).or_(
                    page.locator("h2",has_text="Refine your task")).wait_for(timeout=160000)
                assert page.get_by_role("button",name="Pause",exact=True).is_visible()
                assert page.locator(".room-position").is_visible()
            else:
                page.get_by_role("button", name="Start live run").wait_for(timeout=160000)
            print(robot, page.locator(".checks").inner_text(), flush=True)
            assert page.locator(".checks .passed").count() == 4
            if not args.kitchen: choose_menu_option(page,"#rate","1")
            assert field.input_value()==prompt
            count = (5 if robot=="go2" else 3) if args.kitchen else (6 if robot=="go2" else 5)
            assert page.locator(".steps li").count() == count
            if not args.kitchen: click("Start live run")
            page.get_by_role("button", name="Pause", exact=True).wait_for()
            page.wait_for_timeout(1800)
            click("Pause")
            page.get_by_role("button", name="Resume", exact=True).wait_for()
            page.locator("#change").fill("x"*121)
            assert page.get_by_role("button",name="Send change").is_disabled()
            assert len(page.locator("#change").input_value())==121
            page.locator("#change").fill("slow down")
            click("Send change")
            page.get_by_text("Reduced speed.", exact=False).first.wait_for(state="attached")
            click("Nudge bowl" if robot=="stretch" else "Nudge robot")
            click("Resume")
            page.wait_for_timeout(3500)
            shot(robot+"-live")
            page.locator("h2", has_text="Task completed").wait_for(timeout=145000)
            assert page.locator("[role=alert]").count() == 0
            print(robot,"live passed",page.locator(".view-bottom").inner_text(),flush=True)
            assert page.locator(".steps .verified").count() == count
            print(page.url,flush=True)
            shot(robot+"-passed")
            page.reload(wait_until="domcontentloaded")
            page.locator("h2", has_text="Task completed").wait_for()
            assert field.input_value()==prompt and page.locator(".steps .verified").count()==count
        except Exception:
            print(page.locator("body").inner_text(), errors, flush=True)
            shot(robot+"-failure")
            raise
    if "go2" in args.robots:
        choose_menu_option(page,"#robot","go2")
        unsupported = 'I am trying out this new simulation to see what the little quadruped can do in the test area. The bowl is the target for this part of the exercise. I will be watching how the robot moves as it completes each visit. For the first part of the task please walk up to the bowl and return to the start. Then walk to the mug, wait there until I give the signal, approach the bowl again, and finally come back to the starting spot.'
        page.locator("#task").fill(unsupported)
        click(train_button)
        page.locator("h2",has_text="Refine your task").wait_for(timeout=70000)
        assert page.locator("#task").input_value()==unsupported
        assert page.locator(".checks").count()==0 and not page.locator(".steps li").count()
        print("Full 424-character mixed request declined",page.url,flush=True)
        shot("unsupported")
    assert not errors, errors
    browser.close()
