"""Re-render the same two recorded camera positions, then try an older RGB image.

Only the pose sequence is replayed offline. The browser renders the registered
kitchen afresh and the worker's production FrameHistory evaluates those pixels.
"""
import argparse
import base64
import json
from math import dist
from pathlib import Path
import sys

import numpy as np
from playwright.sync_api import sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import decode_color, decode_depth
from pipeline.training.vision_api import FrameHistory
from vision_fixtures import camera_packet


def check(browser, args):
    rows=json.loads(args.trace.read_text())
    i=2 if len(rows)==2 else next(i for i,r in enumerate(rows) if r['state']=='replayed' and 'replayedIndex' not in r)
    before,after=rows[i-2:i]
    assert after['state']==before['state']=='tracking' and after['replans']==1
    a,b=before['pose'],after['pose']
    assert a['fov']==b['fov'] and 0<dist(a['eye'],b['eye'])<.002
    page=browser.new_page()
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    page.route("**/vision/start",lambda route:route.fulfill(json=dict(before,ticket="pose-test")))
    data=[]
    history=FrameHistory()
    def capture(route):
        frame=route.request.post_data_json
        assert camera_packet(frame)
        color=decode_color(base64.b64decode(frame['jpeg']))
        depth=decode_depth(base64.b64decode(frame['depthMm']))
        data.append((color,depth))
        if len(data)==1:
            assert not history.repeated(a,color,depth,[])
            route.fulfill(json=dict(after,ticket="original"))
        elif len(data)==2:
            route.fulfill(json=dict(after,pose=history.next_projection(b),ticket="adjusted"))
        else:
            route.fulfill(json=dict(after,state="turning",ticket="done"))
    page.route("**/vision/frame",capture)
    page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
    page.locator("canvas[data-kitchen=ready]").wait_for()
    page.select_option("#vision-robot","go2")
    page.locator("#move").evaluate("""el=>{
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,'1.8');
        el.dispatchEvent(new Event('input',{bubbles:true}));
    }""")
    assert page.locator("#move").input_value()=="1.8"
    page.get_by_text("Start tracking",exact=True).click()
    page.locator('[data-state=turning]').wait_for()
    page.close()
    assert len(data)==3
    changed=history.next_projection(b)
    first,normal,adjusted=data
    assert changed['eye']==b['eye'] and changed['look']==b['look'] and changed['fov']!=b['fov']
    # Same live depth in the negative control. Only RGB comes from the old view.
    stale=history.repeated(changed,first[0],adjusted[1],[])
    original=history.repeated(b,normal[0],normal[1],[])
    fresh=history.repeated(changed,adjusted[0],adjusted[1],[])
    def metric(packet):
        diff=np.abs(history.signature(first[0])-history.signature(packet[0]))
        return int((diff>6).sum())
    result=dict(stepMm=dist(a['eye'],b['eye'])*1000,originalFov=b['fov'],newFov=changed['fov'],
                originalFlagged=original,adjustedFlagged=fresh,staleFlagged=stale,
                originalChangedBlocks=metric(normal),adjustedChangedBlocks=metric(adjusted))
    print(json.dumps(result,indent=2))
    assert original and not fresh and stale


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace',type=Path,nargs='?',
                        default=Path(__file__).resolve().parents[1]/'tests/fixtures/go2-small-step.json')
    parser.add_argument('--url',default='http://127.0.0.1:5197')
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist'])
        check(browser,args)
        browser.close()
