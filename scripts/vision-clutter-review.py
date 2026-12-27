"""Lose and recover a target in the browser while two distinct objects stay visible."""

import argparse
import base64
import json
from pathlib import Path
import sys
import time

import numpy as np
from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet, recolor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS, camera_rays, decode_depth, foreground, layout


def clip_side_depth(packet, pose, index, fill):
    encoded = packet['sideDepthMm'][index]
    depth = decode_depth(base64.b64decode(encoded)).copy()
    eye = np.asarray(pose['eye'])+SIDE_OFFSETS[index]*np.asarray(pose['right'])
    shifted = dict(pose,eye=eye)
    plane = np.asarray(layout()['plane'])
    parts = foreground(shifted,plane,depth).components()
    left = next(p for p in parts if np.median(p.xy[:,0])<1.85)
    cut = np.ones(len(left.cols),bool) if fill=='farther' else left.cols>=np.quantile(left.cols,.75)
    rows,cols = left.rows[cut],left.cols[cut]
    if fill=='floor':
        _,rays = camera_rays(shifted,rows,cols)
        slope = rays[:,2]-rays[:,:2] @ plane[:2]
        floor = np.full(len(rows),5.)
        np.divide(eye[:2] @ plane[:2]+plane[2]-eye[2],slope,out=floor,where=slope<-.001)
        depth[rows,cols] = np.rint(np.where((floor>=.1)&(floor<=5.),floor,5.)*1000)
    elif fill=='farther':
        depth[rows,cols] += 80
    else:
        depth[rows,cols] = 0
    packet['sideDepthMm'][index] = base64.b64encode(depth.tobytes()).decode()
    return int(cut.sum())


def run(browser, robot, args):
    page = browser.new_page(viewport={"width":390,"height":900})
    visible_count = 2 if args.one_bystander else 3
    target_label = 'Selected object' if args.example else 'avocado'
    lesson_mode = 'distance' if args.teach_distance is not None else 'pair' if args.teach_angle is not None else 'example'
    rows, errors, sensors = [], [], []
    phase = "setup"
    prior_pose = None
    approval_frames = 0
    outage_injected = False
    lesson_delayed = False
    clipped = {}

    def fault_camera(route):
        nonlocal approval_frames, outage_injected, lesson_delayed
        if phase=='lesson delay' and not lesson_delayed:
            lesson_delayed = True
            time.sleep(1.15)
        if phase in ('approval delay','clipped approval','recovery delay'):
            approval_frames += 1
            if approval_frames == 2:
                if phase in ('approval delay','recovery delay'):
                    time.sleep(1.15)
                else:
                    packet = route.request.post_data_json
                    clipped[packet['ticket']] = clip_side_depth(packet,prior_pose,args.clip_approval,args.clip_fill)
                    return route.continue_(post_data=json.dumps(packet))
        if phase == 'bystander outage' and not outage_injected:
            outage_injected = True
            time.sleep(1.15)
        if phase == 'duplicate side view' and not outage_injected:
            outage_injected = True
            packet = route.request.post_data_json
            packet['sideDepthMm'][1] = packet['sideDepthMm'][0]
            return route.continue_(post_data=json.dumps(packet))
        route.continue_()

    def record(response):
        nonlocal prior_pose
        if response.url.endswith('/vision/choose'):
            assert set(response.request.post_data_json)=={'ticket','index'}
        if args.example and response.url.endswith('/vision/start'):
            assert response.request.post_data_json=={'robot':robot,'mode':lesson_mode}
        teaching_response = lesson_mode!='example' and response.url.endswith(('/vision/choose','/vision/angle'))
        if teaching_response and response.url.endswith('/vision/angle'):
            assert set(response.request.post_data_json)=={'ticket','action'}
        if not teaching_response and not response.url.endswith(('/vision/start','/vision/frame')):
            return
        if not response.ok:
            errors.append(response.status)
            return
        row = response.json()
        row.pop('ticket')
        if response.url.endswith('/vision/frame'):
            packet = response.request.post_data_json
            assert camera_packet(packet)
            row['clippedPixels'] = clipped.pop(packet['ticket'],0)
            if (args.samples and phase in ('before-loss','hidden','bystander moving','returned')
                    and len(row['detections'])==(visible_count if phase in ('before-loss','returned') else visible_count-1)
                    and sum(sample['phase']==phase for sample in sensors)<3):
                sensors.append(dict(phase=phase,pose=prior_pose,
                                    packet={k:v for k,v in packet.items() if k!='ticket'}))
        prior_pose = row['pose']
        row['phase'] = phase
        rows.append(row)

    def wait(test, label):
        deadline = time.monotonic()+60
        while time.monotonic()<deadline:
            page.wait_for_timeout(50)
            assert not errors, errors
            if rows and test(rows[-1]):
                return rows[-1]
            if rows and rows[-1]['state'] in ('passed','failed','fault'):
                break
        raise AssertionError((robot,label,[(r['state'],[d['label'] for d in r['detections']]) for r in rows[-6:]]))

    def move(selector, value):
        page.locator(selector).evaluate("""(el,value)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(value));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",value)

    def frozen(row):
        return tuple(row[k] for k in ('robotXY','seconds','goalY','replans'))

    def isolate():
        if not args.one_bystander:
            page.locator('#distractor').select_option('')
        page.get_by_role('button',name='Remove third object').click()
        return wait(lambda row:row['state']=='review','isolated original ready to review')

    page.on('response',record)
    page.on('pageerror',lambda error:errors.append(str(error)))
    if (args.delay_teaching or args.delay_approval or args.delay_recovery or args.clip_approval is not None or
            args.bystander_motion in ('interrupted','duplicated')):
        page.route('**/vision/frame',fault_camera)
    try:
        page.goto(args.url+'/?view=vision',wait_until='domcontentloaded')
        page.locator('canvas[data-kitchen=ready]').wait_for()
        page.locator('#vision-robot').select_option(robot)
        if args.example:
            page.get_by_label('Import a local GLB').set_input_files(args.example)
            page.locator('#prop option[value=local]').wait_for(state='attached')
            page.locator('#query').fill('')
            if args.example_challenge=='recolored':
                page.get_by_label('Import a second GLB').set_input_files({
                    'name':'recolored.glb','mimeType':'model/gltf-binary','buffer':recolor(args.example)})
                page.locator('#distractor option[value=local-second]').wait_for(state='attached')
        if not args.one_bystander:
            page.locator('#distractor').select_option('WaterBottle')
            page.locator('#placement:enabled').click()
            move('#crossing',.35)
            move('#second-position',1.45)
        page.get_by_text('Third object',exact=True).click()
        page.locator('#third-prop').select_option(args.moving_prop)
        page.locator('#third-crossing').wait_for()
        move('#third-crossing',-.36)
        move('#third-position',1.40)
        phase = 'before-loss'
        if args.example:
            lesson = {'example':'Choose in camera','pair':'Teach two angles','distance':'Teach two distances'}[lesson_mode]
            first_position = page.locator('#move').input_value()
            page.get_by_role('button',name=lesson).click()
            page.locator('.vision-choice').nth(visible_count-1).wait_for()
            page.get_by_role('button',name='Follow object 2',exact=True).click()
            if lesson_mode!='example':
                turning = wait(lambda row:row['state']=='turning','ready for second view')
                if lesson_mode=='distance':
                    assert page.locator('#move').is_disabled()
                    button = page.get_by_role('button',name='Check this distance')
                    assert button.is_disabled()
                    move('#lesson-distance',args.teach_distance)
                else:
                    button = page.get_by_role('button',name='Check this angle')
                    move('#angle',args.teach_angle)
                if args.delay_teaching:
                    phase = 'lesson delay'
                    button.click()
                    retry = wait(lambda row:row['state']=='retry','expired lesson view requires a retake')
                    assert lesson_delayed and not retry['choices'] and frozen(retry)==frozen(turning)
                phase = 'second view'
                button.click()
                second_view = wait(lambda row:row['state'] in ('retry','choosing'),'second view evaluated')
                assert second_view['state']=='choosing' and second_view['views']==1
                assert all(frozen(row)==frozen(turning) and row['seconds']==0 for row in rows)
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                if lesson_mode=='distance':
                    page.screenshot(path=str(args.out/(robot+'-distance-confirm.png')),full_page=True)
                page.get_by_role('button',name='Confirm same object').click()
                if lesson_mode=='distance':
                    assert page.locator('#move').input_value()==first_position
                else:
                    page.locator('.vision-light summary').click()
                    page.locator('#yaw:enabled').wait_for()
                    move('#yaw',0)
                phase = 'before-loss'
        else:
            page.get_by_role('button',name='Start tracking',exact=True).click()
        before = wait(lambda row:row['state']=='tracking' and
                      len(row['detections'])==visible_count and row['seconds']>.3,
                      'target and bystanders independently in view')
        selected = next(d for d in before['detections'] if d['label']==target_label)
        if lesson_mode!='example':
            assert before['views']==2
        assert abs(selected['xy'][0]-2.02)<.10
        print(robot,'prior detections',[(d['label'],d['xy']) for d in before['detections']],flush=True)
        phase = 'hidden'
        page.get_by_role('button',name='Hide object').click()
        lost = wait(lambda row:row['lostSight'] and not any(
            d['label']==target_label for d in row['detections']),'lost original')
        wait(lambda row:row['seq']>=lost['seq']+14,'sustained loss')
        if args.bystander_motion:
            phase = 'bystander moving'
            last = lost
            initial_y = next(d['xy'][1] for d in before['detections'] if d['xy'][0]<1.85)
            positions = (1.70,) if args.bystander_motion=='jump' else (1.45,1.50,1.55,1.60,1.65,1.70)
            for y in positions:
                move('#third-position',y)
                expected_y = initial_y+y-1.40
                last = wait(lambda row:row['seq']>last['seq'] and row['state']=='lost' and
                            len(row['detections'])==visible_count-1 and any(
                                d['xy'][0]<1.85 and abs(d['xy'][1]-expected_y)<.025
                                for d in row['detections']),'bystander at new position')
            if args.bystander_motion in ('interrupted','duplicated'):
                interrupted = args.bystander_motion=='interrupted'
                phase = 'bystander outage' if interrupted else 'duplicate side view'
                states = ('stale',) if interrupted else ('unverified','replayed')
                fault = wait(lambda row:row['seq']>last['seq'] and row['state'] in states,
                             'moving context camera fault')
                last = wait(lambda row:row['seq']>=fault['seq']+5 and len(row['detections'])==visible_count-1,
                            'fresh frames without the target')
            assert all(frozen(r)==frozen(lost) for r in rows if lost['seq']<=r['seq']<=last['seq'])
        phase = 'returned'
        if args.substitute:
            page.locator('#third-prop').select_option('Avocado')
        if args.example_challenge:
            copy_option = 'local-second' if args.example_challenge=='recolored' else 'local'
            copy_label = 'Other object' if args.example_challenge=='recolored' else target_label
            page.locator('#distractor').select_option(copy_option)
            wait(lambda row:len(row['detections'])==visible_count-1 and any(
                d['xy'][0]>2.22 and d['label']==copy_label and d['similarity'][0]>=.78
                for d in row['detections']),'copy visible with the original hidden')
        if args.move_hidden_target:
            move('#move',1.80)
        page.get_by_role('button',name='Show object').click()
        ambiguous = args.substitute or args.example_challenge=='twin'
        returned = wait(lambda row:len(row['detections'])==visible_count and
                        (not ambiguous or row['state']=='ambiguous'),'original visible again')
        end = wait(lambda row:row['seq']>=returned['seq']+8,'stable return')
        assert all(frozen(r)==frozen(lost) for r in rows if lost['seq']<=r['seq']<=end['seq'])
        print(robot,'return with bystanders',end['state'],flush=True)
        if args.substitute:
            assert not any(r['state']=='review' for r in rows if lost['seq']<=r['seq']<=end['seq'])
            phase = 'distinct restored'
            page.locator('#third-prop').select_option(args.moving_prop)
            distinct = wait(lambda row:len(row['detections'])==visible_count and row['state']=='separate',
                            'lookalike evidence still requires isolation')
            end = wait(lambda row:row['seq']>=distinct['seq']+8,'restored scene still paused')
        if (args.substitute or args.example_challenge or args.require_isolation or
                args.bystander_motion in ('jump','interrupted','duplicated')):
            assert end['state']==('ambiguous' if args.example_challenge=='twin' else 'separate')
            assert not any(r['state']=='review' for r in rows if lost['seq']<=r['seq']<=end['seq'])
            phase = 'isolated'
            end = isolate()
            assert all(frozen(r)==frozen(lost) for r in rows if lost['seq']<=r['seq']<=end['seq'])
        if args.probe and args.clip_approval is None:
            return
        assert end['state']=='review'

        def approve(next_phase):
            nonlocal phase
            page.get_by_role('button',name='Review object').click()
            page.get_by_role('button',name='Confirm original').wait_for()
            phase = next_phase
            page.get_by_role('button',name='Confirm original').click()

        if args.delay_approval:
            approve('approval delay')
            stale = wait(lambda row:row['state']=='stale','second approval frame expired')
            assert any(r['state']=='confirming' and r['phase']=='approval delay'
                       and r['seq']<stale['seq'] for r in rows)
            if args.bystander_motion=='gradual' and len(end['detections'])>1:
                wait(lambda row:row['seq']>stale['seq'] and row['state']=='separate',
                     'expired approval also invalidates moved bystander evidence')
                fresh = isolate()
            else:
                fresh = wait(lambda row:row['seq']>stale['seq'] and row['state']=='review',
                             'expired approval requires another review')
            assert all(frozen(r)==frozen(lost) for r in rows if lost['seq']<=r['seq']<=fresh['seq'])
        if args.clip_approval is not None:
            approve('clipped approval')
            fault = wait(lambda row:row.get('clippedPixels',0)>=12,'partial depth in second approval frame')
            print(robot,'partial side depth',fault['state'],fault['clippedPixels'],flush=True)
            if args.probe:
                return
            assert fault['state'] in ('review','separate','unverified')
            fresh = wait(lambda row:row['seq']>=fault['seq']+2 and row['state']=='review',
                         'clean depth requires a new review')
            assert all(frozen(r)==frozen(lost) for r in rows if lost['seq']<=r['seq']<=fresh['seq'])
        approve('approved')
        wait(lambda row:row['state']=='tracking' and row['seconds']>lost['seconds'],'confirmed original resumes')
        if not args.move_hidden_target:
            move('#move',1.80)
        if args.recover_view:
            wait(lambda row:row['state']=='tracking' and row['replans']==1,'the moved target is tracked')
            page.get_by_role('button',name='Hide object').click()
            lost_again = wait(lambda row:row['state']=='lost' and row['lostSight'],'loss during the approach')
            page.get_by_role('button',name='Remove third object').click()
            if not page.locator('#yaw').is_visible():
                page.locator('.vision-light summary').click()
            phase = 'changed view'
            page.get_by_role('button',name='Show object').click()
            variants = [(0,.75,.5),(-65,.75,.5),(45,-.75,-.5),(0,-1.,-.5),
                        (25,0.,.5),(-40,.5,-.5),(60,1.,.5),(-90,.5,-1.5),
                        (135,0.,0.),(0,0.,0.)]
            recovery = None
            for yaw,exposure,light in variants:
                move('#yaw',yaw)
                move('#exposure',exposure)
                move('#light',light)
                seq = rows[-1]['seq']
                candidate = wait(lambda row:row['seq']>=seq+4,'settled appearance after the scene change')
                assert frozen(candidate)==frozen(lost_again)
                if candidate['state']=='review' and candidate['recoveryReview']:
                    recovery = candidate
                    print(robot,'recovery view',yaw,exposure,light,flush=True)
                    break
            assert recovery is not None, 'No marginal view qualified for visual review.'
            assert frozen(recovery)==frozen(lost_again)
            page.screenshot(path=str(args.out/(robot+'-recovery.png')),full_page=True)
            if args.delay_recovery:
                approval_frames = 0
                approve('recovery delay')
                delayed = wait(lambda row:row['phase']=='recovery delay' and row['state']=='stale','expired recovery frame')
                assert frozen(delayed)==frozen(lost_again)
                recovered_review = wait(lambda row:row['seq']>delayed['seq'] and row['state']=='review',
                                        'the discarded view needs another review')
                assert frozen(recovered_review)==frozen(lost_again)
            approve('recovery approved')
            warmup = wait(lambda row:row['phase']=='recovery approved' and row['state']=='confirming','fresh confirmation after review')
            assert frozen(warmup)==frozen(lost_again)
            resumed = wait(lambda row:row['state']=='tracking' and row['seconds']>lost_again['seconds'],
                           'the same run resumes after recovery')
            for _ in range(2):
                next_stop = wait(lambda row:row['state']=='passed' or (row['state']=='review' and
                                 row['seq']>resumed['seq']),'finish or review from the new position')
                if next_stop['state']=='passed':
                    break
                approve('recovery follow-up')
                warmup = wait(lambda row:row['phase']=='recovery follow-up' and row['state']=='confirming',
                              'fresh confirmation at the new position')
                assert frozen(warmup)==frozen(next_stop)
                resumed = wait(lambda row:row['state']=='tracking' and row['seconds']>next_stop['seconds'],
                               'follow-up review resumes the same run')
        done = wait(lambda row:row['state']=='passed','replan and finish')
        assert done['replans']==1 and abs(done['robotXY'][1]+done['standoff']-1.8)<.12
        print(robot,'finished at',done['robotXY'],flush=True)
    finally:
        (args.out/(robot+'.json')).write_text(json.dumps(rows))
        if args.samples:
            (args.out/(robot+'.sensors')).write_text(json.dumps(sensors))
        page.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:5197')
    parser.add_argument('--robots',nargs='+',default=['g1','go2'])
    parser.add_argument('--out',type=Path,default=Path('.morpheus/training/browser/vision/clutter-review'))
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--samples',action='store_true')
    parser.add_argument('--substitute',action='store_true',help='Replace one bystander with a second avocado during loss')
    parser.add_argument('--delay-approval',action='store_true',help='Expire the second frame of the first approval')
    parser.add_argument('--clip-approval',type=int,choices=[0,1],
                        help='Drop a strip of one side depth view during approval')
    parser.add_argument('--clip-fill',choices=['missing','floor','farther'],default='missing',
                        help='Remove a strip, replace it with floor, or shift the bystander range farther')
    parser.add_argument('--bystander-motion',choices=['gradual','jump','interrupted','duplicated'],
                        help='Move the visible bystander while the target is hidden')
    parser.add_argument('--move-hidden-target',action='store_true',help='Move the original before it reappears')
    parser.add_argument('--one-bystander',action='store_true',help='Test the lantern without the bottle')
    parser.add_argument('--example',type=Path,help='Teach an imported object from the camera without a name')
    lesson = parser.add_mutually_exclusive_group()
    lesson.add_argument('--teach-angle',type=int,choices=range(-180,181,5),metavar='DEGREES',
                        help='Confirm a second taught view at this angle before starting')
    lesson.add_argument('--teach-distance',type=float,metavar='POSITION',
                        help='Confirm a second taught view at this aisle position before starting')
    parser.add_argument('--delay-teaching',action='store_true',help='Expire the first attempt to teach a second view')
    parser.add_argument('--example-challenge',choices=['recolored','twin'],
                        help='Replace the bottle with a recolored or identical copy of the taught object')
    parser.add_argument('--moving-prop',choices=['Lantern','WaterBottle','Avocado'],default='Lantern',
                        help='Fixture to use in the movable third slot')
    parser.add_argument('--require-isolation',action='store_true',
                        help='Require isolation after the return when testing confusable appearances')
    parser.add_argument('--recover-view',action='store_true',help='Review a new appearance after loss during approach')
    parser.add_argument('--delay-recovery',action='store_true',help='Expire a frame confirming the refreshed appearance')
    args = parser.parse_args()
    if args.teach_angle is not None and (not args.example or not args.teach_angle):
        parser.error('--teach-angle needs --example and a nonzero rotation')
    if args.teach_distance is not None and (not args.example or not .25<=args.teach_distance<=1.95):
        parser.error('--teach-distance needs --example and a position from 0.25 to 1.95 m')
    if args.delay_teaching and args.teach_angle is None and args.teach_distance is None:
        parser.error('--delay-teaching needs a second taught view')
    if args.recover_view and (not args.example or not args.one_bystander):
        parser.error('--recover-view needs --example with the one-bystander setup')
    if args.delay_recovery and not args.recover_view:
        parser.error('--delay-recovery needs --recover-view')
    if args.example_challenge and (not args.example or args.one_bystander or args.substitute):
        parser.error('--example-challenge requires --example and the two-bystander setup')
    if args.clip_approval is not None and (not args.one_bystander or args.delay_approval):
        parser.error('--clip-approval requires the one-bystander setup')
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=['--use-angle=metal','--enable-gpu','--ignore-gpu-blocklist'])
        for robot in args.robots:
            run(browser,robot,args)
        browser.close()
