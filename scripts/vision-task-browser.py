"""Run a six-action camera-guided task in the actual kitchen view."""
import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet, choose_menu_option


PARAPHRASE = ("First make your way to the cup on the counter and stay still for one second. "
              "From there, go partway toward the avocado, leaving a gap of 135 centimeters. "
              "Stay at that stop for one second, then continue up the aisle until you're at the usual "
              "stopping distance from the water bottle. Wait there one second before calling it done.")


def run(browser, robot, url, output, block, width, from_training, asset, target, two_targets, next_asset,
        next_target, assisted, reject, same_class_hold, duplicate_teaching_hold, defer_second, deferred_disturbances,
        hidden_handoff, moving_lookalikes, distinct_asset, prelock_swap, delay_first_target):
    page = browser.new_page(viewport={"width":width, "height":900})
    rows, errors, launches = [], [], []
    disturbances = []
    delay_next=False
    swap_window=None
    held_requests=[]
    reviewed=None
    delay_opening=delay_first_target
    teach_first = target=="Selected object"
    teach_next = two_targets and next_target in ("Selected object","Second selected object")
    teach_both = teach_first and teach_next
    def inject(route):
        nonlocal delay_next,delay_opening
        if swap_window=="between" and not held_requests:
            response=route.fetch()
            if response.ok and response.json()["state"]=="confirming":
                held_requests.append((route,response))
            else:
                route.fulfill(response=response)
            return
        if delay_next:
            delay_next=False
            time.sleep(1.15)
        elif delay_opening and rows and rows[-1].get("step")==1 and rows[-1]["state"]=="tracking":
            delay_opening=False
            time.sleep(1.15)
        route.continue_()
    if two_targets:
        page.route("**/vision/frame",inject)
    if prelock_swap:
        def choose_route(route):
            if swap_window=="before":
                held_requests.append((route,None))
            else:
                route.continue_()
        page.route("**/vision/choose",choose_route)
    page.on("request", lambda request: launches.append(request.post_data_json)
            if request.method=="POST" and request.url.endswith(("/api/training","/vision/start")) else None)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def capture(response):
        if response.url.endswith("/vision/choose"):
            assert set(response.request.post_data_json)=={"ticket","index"}
        if response.url.endswith(("/vision/defer","/vision/rescan")):
            assert set(response.request.post_data_json)=={"ticket"}
        if not response.url.endswith(tuple("/vision/"+route for route in ("start","frame","command","choose","defer","rescan"))):
            return
        if not response.ok:
            errors.append((response.status,response.text()))
            return
        if response.url.endswith("/vision/frame"):
            assert camera_packet(response.request.post_data_json)
        rows.append(response.json())

    page.on("response", capture)

    def wait(condition, name, limit=45):
        deadline=time.monotonic()+limit
        while time.monotonic()<deadline:
            page.wait_for_timeout(50)
            assert not errors, errors
            if rows and condition(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("failed","fault","passed"):
                break
        raise AssertionError((robot, name, [(r["state"],r.get("step"),r["seconds"],r["goalY"])
                                            for r in rows[-10:]]))

    def move(y,selector="#move"):
        page.locator(selector).evaluate("""(el,y)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(y));
          el.dispatchEvent(new Event("input",{bubbles:true}));
        }""", y)

    def move_pair(first_y,first_x,other_y,other_x):
        page.evaluate("""positions=>{
          const selectors=['#second-position','#crossing','#third-position','#third-crossing'];
          for(const [i,selector] of selectors.entries()){
            const input=document.querySelector(selector);
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(input,String(positions[i]));
            input.dispatchEvent(new Event('input',{bubbles:true}));
          }
        }""",[first_y,first_x,other_y,other_x])

    def command(text):
        page.locator("#camera-command").fill(text)
        page.get_by_role("button",name="Send command").click()

    def swap_before_lock():
        # Dispatch simulator edits while the camera response is still in flight.
        # The worker receives ordinary live color and depth after the change.
        page.evaluate("""()=>{
          for(const [id,value] of [['distractor',''],['third-prop','Avocado']]){
            const select=document.getElementById(id);
            Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(select,value);
            select.dispatchEvent(new Event('change',{bubbles:true}));
          }
        }""")
        page.locator("#third-position").wait_for()
        move(1.95,"#third-position")
        move(0.,"#third-crossing")

    def frozen(r):
        return [r[k] for k in ("seconds","robotXY","goalY","replans","completed")]

    def review_expired_frame(expired, returned, expected):
        assert returned["targetName"]==expected and len(returned["detections"])==1
        assert returned["detection"]["label"]==expected and returned["interrupted"]
        assert all(frozen(r)==frozen(expired) for r in rows if expired["seq"]<=r["seq"]<=returned["seq"])
        page.get_by_role("button",name="Review object").click()
        page.get_by_role("button",name="Confirm original").click()

    def configure_prompt(field):
        text=field.input_value()
        text=text.replace("avocado",target).replace("water bottle",next_target)
        field.fill(text)
        if block:
            numbered(field)

    def numbered(field):
        steps=field.input_value().rstrip(".").split(", ")
        field.fill("\n".join(f"{i}. {step.removeprefix('then ')}" for i,step in enumerate(steps,1)))

    try:
        if from_training:
            page.goto(url+"/?view=train&room=kitchen",wait_until="domcontentloaded")
            choose_menu_option(page,"#robot",robot)
            field=page.locator("#task")
            field.fill("Go to the plate, then approach the avocado.")
            page.get_by_text("Use the robot’s camera instead",exact=True).click()
            page.get_by_role("button",name="Check camera-guided task").click()
            page.get_by_role("alert").filter(has_text="outside the first-person walking range").wait_for()
            assert not launches
            if assisted:
                def interpret(text):
                    field.fill(text)
                    with page.expect_response(lambda r:r.url.endswith("/vision/interpret"),timeout=125000) as pending:
                        page.get_by_role("button",name="Interpret with OpenAI").click()
                    return pending.value
                if reject:
                    denied=interpret("Could you pick the avocado up, then carry it back to the starting point?")
                    assert denied.status==400 and not launches
                    print(robot,"unsupported manipulation rejected",flush=True)
                response=interpret(PARAPHRASE)
                data=response.json()
                assert response.status==200 and data["modelCalls"]==2, data
                reviewed=data["runTask"]
                assert len(data["instructions"])==6
                assert data["stepTargets"]==["avocado"]*4+["water bottle"]*2
                assert "1.35 m" in data["instructions"][2]
                original=PARAPHRASE
                print(robot,"six reviewed instructions from two API calls",flush=True)
            else:
                example="Two objects" if two_targets else "Follow a moving object"
                page.get_by_role("button",name=example,exact=True).click()
                configure_prompt(field)
                original=field.input_value()
                page.get_by_role("button",name="Check camera-guided task").click()
            preview=page.get_by_role("region",name="Camera task preview")
            preview.get_by_role("listitem").last.wait_for()
            assert preview.get_by_role("listitem").count()==6 and not launches
            if two_targets:
                preview.get_by_text(f"Show the {next_target} between",exact=False).wait_for()
            if defer_second:
                preview.get_by_text("You can teach the second selected object",exact=False).wait_for()
            page.screenshot(path=str(output/(robot+"-preview.png")),full_page=True)
            page.get_by_role("button",name="Open first-person view").click()
            page.wait_for_url("**/?view=vision&draft=*")
            assert target.split()[0] not in page.url
            page.reload(wait_until="domcontentloaded")
            page.locator("canvas[data-kitchen=ready]").wait_for()
            assert page.locator("#vision-robot").input_value()==robot
            assert page.locator("#camera-task").input_value()==original
            if assisted:
                choices=page.get_by_role("region",name="Reviewed instructions")
                assert choices.get_by_role("listitem").count()==6
                camera_task=page.locator("#camera-task")
                camera_task.fill("Approach the avocado.")
                choices.wait_for(state="hidden")
                camera_task.fill(original)
                choices.wait_for()
                assert not launches
            page.get_by_role("link",name="Back to the route page").click()
            page.wait_for_url("**/?view=train&room=kitchen&draft=*")
            assert page.locator("#robot").input_value()==robot and page.locator("#task").input_value()==original
            page.get_by_role("button",name="Open first-person view").click()
            page.locator("canvas[data-kitchen=ready]").wait_for()
            assert not launches and not rows
            move(1.)
        else:
            page.goto(url+"/?view=vision",wait_until="domcontentloaded")
            page.locator("canvas[data-kitchen=ready]").wait_for()
            choose_menu_option(page,"#vision-robot",robot)
            page.get_by_text("Multi-step task",exact=True).click()
            page.get_by_role("button",name="Use the six-step example").click()
            configure_prompt(page.locator("#camera-task"))
            original=page.locator("#camera-task").input_value()
        if asset:
            page.get_by_label("Import a local GLB").set_input_files(asset)
            page.locator("#prop option[value=local]").wait_for(state="attached")
        if next_asset and not defer_second:
            page.get_by_label("Import a second GLB").set_input_files(next_asset)
            page.locator("#distractor option[value=local-second]").wait_for(state="attached")
            choose_menu_option(page,"#distractor:enabled","local-second" if teach_next else "")
        page.get_by_role("button",name="Run kitchen task").click()
        wait(lambda r:bool(r.get("instructions")),"compiled task",limit=90)
        assert launches==[dict(robot=robot,task=reviewed or original)]
        if duplicate_teaching_hold:
            wait(lambda r:len(rows)>=10,"indistinguishable examples held the lesson")
            assert all(r["state"]=="scanning" and not r["choices"] and r["seconds"]==0 and not r["completed"]
                       and r["goalY"] is None for r in rows)
            assert rows[-1]["views"]==0
            print(robot,"kept indistinguishable examples out of enrollment",flush=True)
            return
        if teach_first or teach_next:
            if defer_second:
                assert not page.locator("#distractor option[value=local-second]").count()
                page.get_by_role("button",name="Teach the second object later").click()
            selection = wait(lambda r:r["state"]=="choosing" and len(r["choices"])==(2 if teach_next and not defer_second else 1),
                             "camera selection before the first step")
            assert not defer_second or selection["secondDeferred"]
            assert all(frozen(r)==frozen(selection) and r["seconds"]==0 and not r["completed"] for r in rows)
            page.screenshot(path=str(output/(robot+"-teaching.png")),full_page=True)
            page.get_by_role("button",name="Follow object 2" if teach_next and not teach_both else "Follow object 1",exact=True).click()
            if teach_both and not defer_second:
                second = wait(lambda r:r.get("teachingTarget")==next_target and r["views"]==1,
                              "the second choice is still on the frozen frame")
                assert second["state"]=="choosing" and len(second["choices"])==1
                assert second["seq"]==selection["seq"] and second["ticket"]!=selection["ticket"]
                assert frozen(second)==frozen(selection)
                page.screenshot(path=str(output/(robot+"-second-teaching.png")),full_page=True)
                page.get_by_role("button",name="Follow object 1",exact=True).click()
            if teach_next:
                choose_menu_option(page,"#distractor:enabled","")
            if defer_second:
                page.get_by_text("The robot will stop to learn the second object.",exact=True).wait_for()
        if from_training:
            held=wait(lambda r:r["state"]=="outside" and r["routeLimit"],"hold outside feasible range")
            wait(lambda r:r["seq"]>=held["seq"]+6,"range hold")
            assert all(r["seconds"]==0 and r["goalY"] is None and not r["completed"] for r in rows)
            move(1.55)
        if two_targets:
            if delay_first_target:
                opening_gap=wait(lambda r:r["state"]=="stale" and r.get("step")==1 and not delay_opening,
                                 "expired first-target frame")
                returned=wait(lambda r:r["seq"]>opening_gap["seq"] and r["state"]=="review" and r.get("step")==1,
                              "review the first object after the expired frame")
                review_expired_frame(opening_gap,returned,target)
                print(robot,"recovered the first target after the expired frame",flush=True)
            wait(lambda r:r.get("step")==5 and r["targetHandoff"],"new target")
            wrong_label = "Other object" if teach_next and not teach_both else target
            if defer_second:
                wrong=wait(lambda r:r["deferredTeaching"] and r["state"]=="scanning","later teaching stop")
            else:
                wrong=wait(lambda r:r["state"] in (("lost","separate") if teach_next else ("lost",)) and
                           any(d["label"]==wrong_label for d in r["detections"]),"previous object cannot authorize the next leg")
            assert wrong["targetName"]==next_target and len(wrong["completed"])==4
            delay_next=True
            stale=wait(lambda r:r["state"]=="stale","delayed handoff frame")
            if defer_second:
                before=len(rows)
                move(1.75)
                wait(lambda r:len(rows)>=before+7,"moved first object cannot be taught as second")
                page.get_by_text("Rotation and lighting",exact=True).click()
                before=len(rows)
                move(15.,"#yaw")
                wait(lambda r:len(rows)>=before+5,"rotated first object cannot be taught as second")
                if deferred_disturbances:
                    for yaw,light,exposure in ((45,0,0),(90,0,0),(135,0,0),(180,0,0),
                                               (0,-1,0),(0,1,0),(0,0,-1),(0,0,.5),
                                               (90,-1,.5),(-90,1,-.5)):
                        before=len(rows)
                        interrupted=yaw==135
                        if interrupted:
                            delay_next=True
                        move(yaw,"#yaw")
                        move(light,"#light")
                        move(exposure,"#exposure")
                        wait(lambda r:len(rows)>=before+4 or r["state"]=="choosing","challenge the first object's identity")
                        held=rows[before:]
                        accepted=any(r["choices"] for r in held)
                        disturbances.append(dict(yaw=yaw,light=light,exposure=exposure,fromReply=before,
                                                 throughReply=len(rows)-1,offered=accepted))
                        print(robot,"yaw/light/exposure",yaw,light,exposure,"offered",accepted,flush=True)
                        if accepted:
                            page.screenshot(path=str(output/(robot+"-wrong-choice.png")),full_page=True)
                        assert not accepted, (robot,yaw,light,exposure,"first object offered at step five")
                        assert all(frozen(r)==frozen(wrong) for r in held)
                        if interrupted:
                            assert any(r["state"]=="stale" for r in held)
                    move(0,"#yaw")
                    move(0,"#light")
                    move(0,"#exposure")
                page.get_by_text("Rotation and lighting",exact=True).click()
                assert all(not r["choices"] and frozen(r)==frozen(wrong) for r in rows[rows.index(wrong):])
                page.get_by_role("status").filter(has_text="Waiting to teach the second object").wait_for()
            else:
                wait(lambda r:r["seq"]>=stale["seq"]+5,"hold with wrong object")
                assert all(frozen(r)==frozen(wrong) for r in rows if r["seq"]>=wrong["seq"])
                display_target = next_target.lower() if teach_next else next_target
                page.get_by_role("status").filter(has_text=f"Looking for the {display_target}").wait_for()
            assert not page.get_by_text("Your task is ready to review.",exact=False).count()
            page.screenshot(path=str(output/(robot+"-handoff.png")),full_page=True)
            if same_class_hold:
                move(1.80)
                moved = wait(lambda r:any(d["label"]==target and d["xy"][1]>1.65 for d in r["detections"]),
                             "the taught instance is still visible after moving it")
                settled = wait(lambda r:r["seq"]>=moved["seq"]+8,"hold for a different instance")
                assert all(frozen(r)==frozen(wrong) for r in rows if wrong["seq"]<=r["seq"]<=settled["seq"])
                assert settled["targetHandoff"] and settled["targetName"]==next_target
                print(robot,"waited for a different instance",flush=True)
                return
            if teach_both and not defer_second:
                move(1.75)
                shifted_first = wait(lambda r:any(d["label"]==target and d["xy"][1]>1.65 for d in r["detections"]),
                                     "moving the first taught object cannot satisfy the second step")
                assert all(frozen(r)==frozen(wrong) for r in rows if wrong["seq"]<=r["seq"]<=shifted_first["seq"])
            if hidden_handoff:
                page.get_by_text("Rotation and lighting",exact=True).click()
                hidden_moves = ((135,1.95,0,0),(-110,1.40,-.5,0),(105,1.90,-.5,.25),
                                (180,1.45,0,0),(100,1.95,-.75,-1),(-110,1.40,0,-.75))
                for yaw,position,light,exposure in hidden_moves:
                    page.get_by_role("button",name="Hide object").click()
                    before=len(rows)
                    move(position)
                    move(yaw,"#yaw")
                    move(light,"#light")
                    move(exposure,"#exposure")
                    wait(lambda r:len(rows)>=before+6,"observe empty aisle before the first object returns")
                    before=len(rows)
                    delay_next=True
                    page.get_by_role("button",name="Show object").click()
                    wait(lambda r:len(rows)>=before+6 or r["state"]=="choosing","reject the turned and relocated first object")
                    seen=rows[before:]
                    accepted=any(r["choices"] for r in seen)
                    disturbances.append(dict(yaw=yaw,position=position,light=light,exposure=exposure,hidden=True,
                                             fromReply=before,throughReply=len(rows)-1,offered=accepted))
                    print(robot,"hidden move/yaw/light/exposure",position,yaw,light,exposure,"offered",accepted,flush=True)
                    if accepted:
                        page.screenshot(path=str(output/(robot+"-wrong-hidden-choice.png")),full_page=True)
                    assert not accepted, (robot,position,yaw,"relocated first object offered at step five")
                    assert any(r["state"]=="stale" for r in seen)
                    assert all(frozen(r)==frozen(wrong) for r in seen)
            page.get_by_role("button",name="Hide object").click()
            if hidden_handoff:
                move(0,"#yaw")
                move(0,"#light")
                move(0,"#exposure")
                page.get_by_text("Rotation and lighting",exact=True).click()
            if defer_second:
                page.get_by_label("Import a second GLB").set_input_files(next_asset)
                page.locator("#distractor option[value=local-second]").wait_for(state="attached")
            choose_menu_option(page,"#distractor","local-second" if next_asset else "WaterBottle")
            if defer_second:
                page.locator("#placement:enabled").click()
                move(1.65,"#second-position")
                move(0.,"#crossing")
                if moving_lookalikes:
                    preview=wait(lambda r:r["state"]=="choosing" and len(r["choices"])==1,"isolated target preview")
                    page.get_by_role("button",name="Adjust the scene").click()
                    wait(lambda r:r["state"]=="adjusting","pause to introduce another avocado")
                    assert page.request.post(url+"/api/training/vision/choose",
                                             data={"ticket":preview["ticket"],"index":0}).status==400
                    page.locator(".vision-third summary").click()
                    choose_menu_option(page,"#third-prop","Avocado")
                    page.locator("#third-position").wait_for()
                    move_pair(1.65,0.,1.10,-.16)
                    before=len(rows)
                    delay_next=True
                    page.get_by_role("button",name="Check this view").click()
                    conflict_seen=False
                    arrangements = ((1.65,0.,1.10,-.16),(1.85,-.07,1.35,.08),(1.70,.11,1.45,-.07),
                                    (1.75,0.,1.45,0.),(1.15,.04,1.75,-.15),(1.65,0.,1.15,.30))
                    for case, positions in enumerate(arrangements):
                        if case:
                            before=len(rows)
                            move_pair(*positions)
                        wait(lambda r:len(rows)>=before+7 or r["state"]=="choosing","hold while similar objects move")
                        seen=rows[before:]
                        accepted=any(r.get("choices") for r in seen)
                        disturbances.append(dict(pair=positions,fromReply=before,throughReply=len(rows)-1,offered=accepted))
                        print(robot,"moving lookalikes",positions,"offered",accepted,flush=True)
                        if accepted:
                            page.screenshot(path=str(output/(robot+"-ambiguous-preview.png")),full_page=True)
                        assert not accepted, (robot,positions,"similar objects were offered for teaching")
                        assert all(frozen(r)==frozen(wrong) for r in seen)
                        if seen[-1]["state"]=="ambiguous":
                            page.get_by_role("status").filter(has_text="Similar objects in view").wait_for()
                            conflict_seen=True
                        if not case:
                            assert any(r["state"]=="stale" for r in seen)
                    assert conflict_seen
                    if distinct_asset:
                        # The lower Go2 view needs room between the near props and the duck.
                        if robot=="go2":
                            move_pair(1.10,-.22,1.35,.28)
                        page.get_by_label("Import a local GLB").set_input_files(distinct_asset)
                        page.locator("#prop:enabled").wait_for()
                        move(1.85 if robot=="go2" else .85)
                        before=len(rows)
                        page.get_by_role("button",name="Show object").click()
                        available=wait(lambda r:r["state"]=="choosing","a distinct third object can still be offered")
                        assert len(available["choices"])==1 and all(frozen(r)==frozen(wrong) for r in rows[before:])
                        page.screenshot(path=str(output/(robot+"-distinct-in-clutter.png")),full_page=True)
                        page.get_by_role("button",name="Adjust the scene").click()
                        wait(lambda r:r["state"]=="adjusting","return to the intended target")
                        page.get_by_role("button",name="Hide object").click()
                        page.get_by_role("button",name="Remove third object").click()
                        move(1.65,"#second-position")
                        move(0.,"#crossing")
                        page.get_by_role("button",name="Check this view").click()
                    else:
                        page.get_by_role("button",name="Remove third object").click()
                second=wait(lambda r:r["state"]=="choosing" and r["deferredTeaching"],"imported object offered at step five")
                assert second["teachingTarget"]==next_target and second["views"]==1 and len(second["choices"])==1
                assert all(frozen(r)==frozen(wrong) for r in rows[rows.index(wrong):])
                page.get_by_role("button",name="Adjust the scene").click()
                adjusted=wait(lambda r:r["state"]=="adjusting","clear the preview and wait for adjustments")
                assert not adjusted["choices"] and adjusted["views"]==1 and frozen(adjusted)==frozen(wrong)
                assert adjusted["ticket"]!=second["ticket"]
                choose_url=url+"/api/training/vision/choose"
                assert page.request.post(choose_url,data={"ticket":second["ticket"],"index":0}).status==400
                assert page.request.post(choose_url,data={"ticket":adjusted["ticket"],"index":0}).status==400
                if prelock_swap:
                    details=page.locator(".vision-third")
                    if details.get_attribute("open") is None:
                        details.locator("summary").click()
                    choose_menu_option(page,"#third-prop","Avocado")
                    page.get_by_role("button",name="Remove third object").click()
                count=len(rows)
                move(1.60,"#second-position")
                page.wait_for_timeout(350)
                assert len(rows)==count
                delay_next=True
                page.get_by_role("button",name="Check this view").click()
                second=wait(lambda r:r["state"]=="choosing" and r["deferredTeaching"],"fresh late teaching retake")
                assert second["views"]==1 and len(second["choices"])==1
                assert any(r["state"]=="stale" and not r["choices"] for r in rows[count:])
                assert all(frozen(r)==frozen(wrong) for r in rows[rows.index(wrong):])
                page.screenshot(path=str(output/(robot+"-late-choice.png")),full_page=True)
                swap_window=prelock_swap
                page.get_by_role("button",name="Follow object 1",exact=True).click()
                if prelock_swap:
                    end_wait=time.monotonic()+10
                    while not held_requests and time.monotonic()<end_wait:
                        page.wait_for_timeout(20)
                    assert held_requests, "camera did not reach the swap window"
                    route,response=held_requests[0]
                    if response is not None:
                        assert response.json()["state"]=="confirming"
                    swap_before_lock()
                    swap_window=None
                    if response is None:
                        route.continue_()
                    else:
                        route.fulfill(response=response)
                    changed=wait(lambda r:r["state"]=="adjusting" or
                                 (r["state"]=="tracking" and not r["targetHandoff"]),"hold on a substituted object")
                    if changed["state"]!="adjusting":
                        page.screenshot(path=str(output/(robot+"-wrong-first-lock.png")),full_page=True)
                    assert changed["state"]=="adjusting" and changed.get("selectionChanged"), (
                        robot,prelock_swap,changed["state"],changed["seconds"],changed["goalY"])
                    assert frozen(changed)==frozen(wrong) and changed["views"]==1
                    assert page.request.post(choose_url,data={"ticket":second["ticket"],"index":0}).status==400
                    page.get_by_role("status").filter(has_text="Camera selection changed").wait_for()
                    page.screenshot(path=str(output/(robot+"-selection-changed.png")),full_page=True)
                    page.get_by_role("button",name="Remove third object").click()
                    choose_menu_option(page,"#distractor","local-second")
                    page.locator("#second-position").wait_for()
                    move(1.60,"#second-position")
                    page.get_by_role("button",name="Check this view").click()
                    second=wait(lambda r:r["state"]=="choosing" and len(r["choices"])==1,"fresh choice of the original")
                    page.get_by_role("button",name="Follow object 1",exact=True).click()
            else:
                page.locator("#placement:enabled").click()
                move(1.65,"#second-position")
                move(0.,"#crossing")
            if teach_next and not defer_second:
                review = wait(lambda r:r["state"]=="review" and r["targetHandoff"],"review the taught object at handoff")
                assert frozen(review)==frozen(wrong)
                page.get_by_role("button",name="Review object").click()
                page.get_by_role("button",name="Confirm original").click()
            matched=wait(lambda r:r["state"]=="tracking" and r["targetName"]==next_target
                         and not r["targetHandoff"] and r["goalY"]>wrong["goalY"]+.19,"second target acquired")
            assert matched["completed"]==wrong["completed"] and matched["replans"]==0
            if defer_second:
                sample=rows[rows.index(second)+1:rows.index(matched)]
                assert sample[0]["views"]==2 and not sample[0]["deferredTeaching"]
                assert any(r["state"]=="confirming" for r in sample)
                assert all(frozen(r)==frozen(wrong) for r in sample)
            command("pause")
            paused=wait(lambda r:r["state"]=="paused","second target pause")
            move(1.9,"#second-position")
            moved=wait(lambda r:r["seq"]>=paused["seq"]+7 and any(
                d["label"]==next_target and d["xy"][1]>1.8 for d in r["detections"]),"move second target")
            assert all(frozen(r)==frozen(paused) for r in rows if paused["seq"]<=r["seq"]<=moved["seq"])
            command("resume")
            replanned=wait(lambda r:r["state"]=="tracking" and r["replans"]==1,"second target replan")
            assert replanned["goalY"]>matched["goalY"]+.19 and replanned["completed"]==wrong["completed"]
            end=wait(lambda r:r["state"]=="passed" or (delay_first_target and r["state"]=="review"
                     and r.get("step")==6 and r["interrupted"]),"six verified steps across two targets")
            if end["state"]=="review":
                expired=next(r for r in reversed(rows) if r["seq"]<end["seq"] and r["state"]=="stale" and r.get("step")==6)
                assert abs(end["detection"]["xy"][1]-1.9)<.12
                review_expired_frame(expired,end,next_target)
                print(robot,"recovered the final hold after another expired frame",flush=True)
                end=wait(lambda r:r["state"]=="passed","finish the final hold after review")
            assert [r["cameraTarget"] for r in end["completed"]]==[target]*4+[next_target]*2
            assert not any(r["contact"] for r in end["completed"])
            assert abs(end["robotXY"][1]+end["standoff"]-1.90)<.14
            page.get_by_role("status").filter(has_text="Task completed").wait_for()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=str(output/(robot+"-steps.png")),full_page=True)
            print(robot,"two targets passed",end["seconds"],"simulated seconds",flush=True)
            return
        start=wait(lambda r:r.get("step")==3 and r["state"]=="tracking","camera checkpoint")
        print(robot,"mapped stop and wait verified at",start["seconds"],flush=True)

        command("pause")
        first=wait(lambda r:r["operatorPaused"] and r["state"]=="paused","pause acknowledged")
        seq=first["seq"]
        move(1.90)
        check=wait(lambda r:r["seq"]>=seq+7 and any(d["label"]==target and d["xy"][1]>1.8
                   for d in r["detections"]),"target moved during pause")
        assert frozen(first)==frozen(check)
        assert all(frozen(r)==frozen(first) for r in rows if seq<=r["seq"]<=check["seq"])
        if block:
            choose_menu_option(page,"#distractor","WaterBottle")
            page.locator("#placement:enabled").click()
            wait(lambda r:r["state"]=="blocked" and r["operatorPaused"],"bottle blocks replacement")
        command("resume")
        if block:
            held=wait(lambda r:r["state"]=="blocked" and not r["operatorPaused"],"resumed into obstruction")
            end=wait(lambda r:r["seq"]>=held["seq"]+5,"hold behind bottle")
            assert all(r["state"]=="blocked" and frozen(r)==frozen(first) for r in rows
                       if held["seq"]<r["seq"]<=end["seq"])
            choose_menu_option(page,"#distractor","")
        resumed=wait(lambda r:r["replans"]==1 and r["state"]=="tracking","replacement stop accepted")
        assert resumed["goalY"]>first["goalY"]+.25
        assert resumed["completed"]==first["completed"]
        changes=[row for row in resumed["routeChanges"] if row["cause"]=="camera target moved"]
        assert len(changes)==1 and changes[0]["step"]==3
        assert abs(changes[0]["fromY"]-first["goalY"])<1e-6
        assert abs(changes[0]["toY"]-resumed["goalY"])<1e-6
        assert ["pause","resume"]==resumed["interventions"]
        print(robot,"camera checkpoint shifted",round(resumed["goalY"]-first["goalY"],3),flush=True)

        command("slow down")
        wait(lambda r:"slower" in r["interventions"],"speed changed")
        last=wait(lambda r:r["state"]=="passed","six actions")
        assert [r["action"] for r in last["completed"]]==["cup","wait1","visual1","wait1","visual2","wait1"]
        assert [r["hold"] for r in last["completed"]]==[.5,1.,.5,1.,.5,1.]
        assert not any(r["contact"] for r in last["completed"])
        assert abs(last["robotXY"][1]+last["standoff"]-1.90)<.14
        page.get_by_role("status").filter(has_text="Task completed").wait_for()
        assert page.get_by_role("listitem").filter(has_text="verified").count()==6
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        progress=page.get_by_role("region",name="Task progress")
        assert progress.get_by_role("list").evaluate("(el)=>el.scrollHeight <= el.clientHeight")
        page.screenshot(path=str(output/(robot+"-steps.png")),full_page=True)
        print(robot,"passed",last["seconds"],"simulated seconds",flush=True)
    finally:
        page.remove_listener("response",capture)
        (output/(robot+".json")).write_text(json.dumps(rows))
        if deferred_disturbances or hidden_handoff or moving_lookalikes:
            (output/(robot+"-disturbances.json")).write_text(json.dumps(disturbances,indent=2))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--block",action="store_true")
    parser.add_argument("--width",type=int,default=1280)
    parser.add_argument("--from-training",action="store_true")
    parser.add_argument("--two-targets",action="store_true")
    parser.add_argument("--assisted",action="store_true")
    parser.add_argument("--reject",action="store_true")
    parser.add_argument("--asset",type=Path)
    parser.add_argument("--target",default="avocado")
    parser.add_argument("--next-asset",type=Path)
    parser.add_argument("--next-target",default="water bottle")
    parser.add_argument("--teach-target",choices=("first","next","both"))
    parser.add_argument("--same-class-hold",action="store_true",help="Move the taught first object during a named same-class handoff")
    parser.add_argument("--duplicate-teaching-hold",action="store_true",help="Verify two identical imports cannot be taught as distinct targets")
    parser.add_argument("--defer-second",action="store_true",help="Import and teach the second object only at its task step")
    parser.add_argument("--deferred-disturbances",action="store_true",help="Turn and relight the first object during later teaching")
    parser.add_argument("--hidden-handoff",action="store_true",help="Move and turn the first object while hidden from the camera")
    parser.add_argument("--moving-lookalikes",action="store_true",help="Place a second avocado near an imported avocado in late teaching")
    parser.add_argument("--distinct-asset",type=Path,help="Also offer a visually different import while both lookalikes are visible")
    parser.add_argument("--prelock-swap",choices=("before","between"),help="Substitute a duplicate avocado before tracking locks")
    parser.add_argument("--delay-first-target",action="store_true",help="Expire a frame at the first stop and review the original")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/task"))
    args=parser.parse_args()
    if args.teach_target and (not args.two_targets or args.assisted or
            (args.teach_target in ("first","both") and not args.asset) or
            (args.teach_target in ("next","both") and not args.next_asset)):
        parser.error("--teach-target needs a two-target task and an imported object in the corresponding slot")
    if args.teach_target=="first":
        args.target="Selected object"
    elif args.teach_target=="next":
        args.next_target="Selected object"
    elif args.teach_target=="both":
        args.target="Selected object"
        args.next_target="Second selected object"
    if args.same_class_hold and (args.teach_target!="first" or args.next_asset):
        parser.error("--same-class-hold needs --teach-target first and the object's class as --next-target")
    if args.duplicate_teaching_hold and (args.teach_target!="both" or args.asset!=args.next_asset):
        parser.error("--duplicate-teaching-hold needs the same import in both taught slots")
    if args.defer_second and (args.teach_target!="both" or args.duplicate_teaching_hold):
        parser.error("--defer-second needs two distinct taught targets")
    if args.deferred_disturbances and not args.defer_second:
        parser.error("--deferred-disturbances needs --defer-second")
    if args.hidden_handoff and not args.defer_second:
        parser.error("--hidden-handoff needs --defer-second")
    if args.moving_lookalikes and not args.defer_second:
        parser.error("--moving-lookalikes needs --defer-second with an avocado as the second import")
    if args.distinct_asset and not args.moving_lookalikes:
        parser.error("--distinct-asset needs --moving-lookalikes")
    if args.prelock_swap and not args.defer_second:
        parser.error("--prelock-swap needs --defer-second with an avocado as the second import")
    if args.delay_first_target and not (args.two_targets or args.assisted):
        parser.error("--delay-first-target needs a two-target task")
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            run(browser,robot,args.url,args.out,args.block,args.width,args.from_training or args.two_targets or args.assisted,args.asset,args.target,
                args.two_targets or args.assisted,args.next_asset,args.next_target,args.assisted,args.reject,
                args.same_class_hold,args.duplicate_teaching_hold,args.defer_second,args.deferred_disturbances,
                args.hidden_handoff,args.moving_lookalikes,args.distinct_asset,args.prelock_swap,args.delay_first_target)
        browser.close()
