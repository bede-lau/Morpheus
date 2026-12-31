import assert from 'node:assert/strict';
import { discoveryPose } from './discovery-player.ts';

test('replay uses the recorded wrist geometry orientation rather than a commanded yaw',()=>{
  const angle=.6;
  const palm={pos:[1.1,.86,.8],quat:[Math.cos(angle/2),0,0,Math.sin(angle/2)]};
  assert.deepEqual(discoveryPose(palm),[0,0,Math.sin(angle/2),Math.cos(angle/2)]);
});
import { test } from 'node:test';
import { canReplay, customPropRevision, customScene, fillCounter, kitchenStarters, graspSourceSummary, stoppedExplanation, stoppedBeforeMotion, recognitionSummary, replayFrames, showDiscoveryScene, type Run } from './discovery-player.ts';
import { doorCamera, cameraBackdrop, cameraBackdropSummary, cameraRows, cameraSummary, cameraTrace, decisionAt, discoveryLocation, discoveryUrl, draft, evidenceRows, frameIndex, frameTime, goalMarkers, refusedActions, suggestActions, type RoomAction, initialDiscoveryPlayer, initialPlayback, isManipulationTask, manipulationCamera, playbackStart, statusBuckets, statusRuns, taskHelp, updateDiscoveryPlayer, updatePlayback, visibilityLabel, type Decision, type DiscoveryFrame, type Evidence } from './discovery-player.ts';

test('kitchen starters always include the target and keep the two bottles separate',()=>{
  const names=['cup','sponge','water bottle','bottle','tape roll'];
  const choices=kitchenStarters(names,3);
  assert.deepEqual(choices.map(c=>c.task),names.map(n=>'Pick up the '+n));
  for(const {task,props} of choices){
    assert.ok(props.includes(task.slice('Pick up the '.length)));
    assert.equal(props.filter(p=>p.endsWith('bottle')).length,1);
    assert.equal(props.length,3);
    assert.deepEqual(customScene(props,'0','tabletop'),{props,seed:0,layout:'tabletop'});
  }
  assert.deepEqual(kitchenStarters(names,2),[]);
  assert.deepEqual(kitchenStarters(names.slice(0,3),3),choices.slice(0,3));
  assert.deepEqual(kitchenStarters([],3),[]);
});

test('filling a counter preserves user choices and avoids a second ambiguous bottle',()=>{
  const names=['bottle','water bottle','sponge','cup','tape roll','local-book'];
  const empty=['','',''];
  assert.deepEqual(fillCounter(empty,'Pick up the water bottle',names,{}),['water bottle','cup','sponge']);
  assert.deepEqual(fillCounter(empty,'Pick up the bottle',names,{}),['bottle','cup','sponge']);
  assert.deepEqual(fillCounter(['tape roll','','water bottle'],'Lift the red book',names,{'local-book':'Red book'}),['tape roll','local-book','water bottle']);
  assert.deepEqual(fillCounter(['bottle',''],'',['bottle','water bottle'],{}),['bottle','']);
  assert.deepEqual(empty,['','','']);
});

test('custom requests opt into improved colors only when a local prop is selected',()=>{
  assert.deepEqual(customPropRevision(['fish','local-mug']),{prop_revision:'improved'});
  assert.deepEqual(customPropRevision(['fish','truck']),{});
  assert.deepEqual(customPropRevision([]),{});
});

test('grasp source explains nominal results without implying a failed adjustment succeeded',()=>{
  const run:Run={id:'sample',room:'kitchen',task:'Pick up the mug',kind:'semantic-lift',status:'passed',frames:[],
    progress:{stage:'done',trial:1,budget:48,best:0,source:'reuse'},revalidation:{passed:3,total:3}};
  const accepted={executed:true,success:true};
  const rejected={executed:true,success:false};
  assert.equal(graspSourceSummary({...run,source:'frozen_replay'}),'Reused the saved grasp unchanged');
  assert.equal(graspSourceSummary({...run,source:'frozen_replay',status:'failed'}),'Tried the saved grasp unchanged');
  assert.equal(graspSourceSummary({...run,source:'visual_transfer',grasp_transfer:accepted}),
    "Adjusted the saved grasp to the object's new position using fresh depth");
  assert.equal(graspSourceSummary({...run,source:'visual_transfer',status:'failed',
    failure_code:'held_starts_failed',grasp_transfer:accepted}),
    "Adjusted the saved grasp to the object's new position using fresh depth");
  for (const grasp_transfer of [rejected,{executed:false,success:true},null,undefined]){
    assert.equal(graspSourceSummary({...run,source:'visual_transfer',grasp_transfer}),
      'The saved grasp could not be adjusted successfully');
  }
  assert.equal(graspSourceSummary({...run,source:'rediscovery',grasp_transfer:rejected}),
    "The saved grasp didn't work. Searched for a new grasp");
  assert.equal(graspSourceSummary({...run,source:'search'}),'Searched for a new grasp');
});

test('legacy progress uses exactly the original source wording',()=>{
  const run:Run={id:'legacy',room:'kitchen',task:'Pick up the mug',status:'passed',frames:[],
    progress:{stage:'done',trial:1,budget:48,best:0,source:'reuse'},revalidation:{passed:3,total:3}};
  assert.equal(graspSourceSummary(run),'From the skill library');
  assert.equal(graspSourceSummary({...run,progress:{...run.progress,source:'search'}}),'Discovered fresh');
  assert.equal(graspSourceSummary({...run,status:'failed',progress:{...run.progress,source:'search'}}),'Fresh search');
  assert.equal(graspSourceSummary({...run,progress:{...run.progress,source:undefined}}),undefined);
});

test('custom scene is independent of the prompt and validates prop uniqueness and seed',()=>{
  const props=['lantern','fish','truck'];
  assert.deepEqual(customScene(props,'41','tabletop'),{props,seed:41,layout:'tabletop'});
  for(const seed of ['','-1','1.5','4294967296'])assert.equal(customScene(props,seed,'tabletop'),null);
  assert.equal(customScene(['fish','fish','truck'],'41','tabletop'),null);
  assert.equal(customScene(['fish','','truck'],'41','tabletop'),null);
  const larger=Array.from({length:16},(_,i)=>'local-prop-'+i);
  assert.deepEqual(customScene(larger,'41','tabletop',24),{props:larger,seed:41,layout:'tabletop'});
  assert.equal(customScene(larger,'41','tabletop',15),null);
});

test('partial custom validation never disables physical wrist replay or implies qualification',()=>{
  const frames=[0,.6].map((tool_yaw,time)=>({tool_yaw,time,phase:'control',progress:time,geoms:[],objects:[]}));
  const run:Run={id:'sample',room:'kitchen',task:'Pick up the fish',status:'failed',kind:'semantic-lift',
    props:['lantern','fish','truck'],frames,wrist_attempts:[{frames}],
    progress:{stage:'done',trial:1,budget:48,best:0},revalidation:{passed:2,total:3}};
  assert.equal(run.status,'failed');
  assert.equal(canReplay(run,-1),true);
  assert.equal(canReplay(run,0),true);
  assert.equal(replayFrames(run,0)[1].tool_yaw,.6);
  assert.equal(canReplay(run,1),false);
  assert.equal(canReplay({...run,frames:[],wrist_attempts:[]},-1),false);
  assert.equal(canReplay({...run,status:'refine'},0),false);
  assert.equal(showDiscoveryScene(true,[]),false);
  assert.equal(showDiscoveryScene(true,frames.slice(0,1)),false);
  assert.equal(showDiscoveryScene(true,replayFrames(run,0)),true);
  assert.equal(showDiscoveryScene(false,[]),true);
});

test('pre-camera refusal shows the request and logged reason without camera telemetry',()=>{
  const reason='Static camera views cannot verify the requested functional state.';
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the broken flashlight',
    status:'failed',failure_code:'unsupported_description',frames:[],error:reason,
    recognition:{status:'unsupported_description',query:'broken flashlight'},
    camera:{frames:[],stride:8,stored:0},perception:{blind:false,first_seen_s:{}},
    progress:{stage:'done',trial:0,budget:48,best:null},revalidation:{passed:0,total:3}};
  assert.deepEqual(recognitionSummary(run),{
    refused:true,text:'Request: Pick up the broken flashlight — '+reason,
  });
  assert.equal(run.error,reason);
  assert.equal(recognitionSummary({...run,recognition:null}),null);
});

test('a refusal with no commanded control steps explains the stop and never reports a grasp search',()=>{
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the tiger',
    status:'failed',source:'search',frames:[],error:'The selected object matches a different verified skill.',
    commanded_control_steps:0,
    recognition:{status:'ambiguous',query:'tiger',candidates:3,model:'SigLIP2',cross_skill_memory:{label:'bear'}},
    progress:{stage:'done',trial:0,budget:48,best:-99},revalidation:{passed:0,total:3}};
  assert.equal(stoppedBeforeMotion(run),true);
  assert.equal(graspSourceSummary(run),undefined);
  assert.deepEqual(recognitionSummary(run),{refused:true,
    text:'The camera saw a closer match for ‘bear’ than for ‘tiger’. · 3 depth candidates · SigLIP2'});
});

test('each refusal reason is worded from the recorded status and memory only',()=>{
  const base:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'',status:'failed',frames:[],
    commanded_control_steps:0,recognition:null,
    progress:{stage:'done',trial:0,budget:48,best:-99},revalidation:{passed:0,total:0}};
  const say=(match:NonNullable<Run['recognition']>)=>recognitionSummary({...base,recognition:match})!.text;
  // Zero controls alone never imply a conflicting skill.
  assert.equal(say({status:'ambiguous',query:'tiger'}),'The camera could not identify a single target.');
  assert.equal(say({status:'absent',query:'mug'}),'The camera could not find ‘mug’.');
  assert.equal(say({status:'ambiguous',query:'tiger',cross_skill_memory:null}),
    'The camera could not identify a single target.');
  assert.equal(say({status:'ambiguous',query:'tiger',cross_skill_memory:{}}),
    'The camera could not identify a single target.');
  assert.equal(say({status:'absent',query:'mug',cross_skill_memory:{label:'bear'}}),
    'The camera saw a closer match for ‘bear’ than for ‘mug’.');
  // Missing data gets a neutral fallback.
  assert.equal(say({status:'ambiguous'}),'The camera could not identify a single target.');
  assert.equal(say({status:'absent'}),'The camera could not find the requested object.');
  // A description the camera cannot confirm names the actual query and suggests a simpler one.
  assert.equal(say({status:'unsupported_description',query:'small metal lantern'}),
    'The camera couldn’t confirm the full description ‘small metal lantern’. Try a simpler description.');
  assert.equal(say({status:'unsupported_description',query:'broken flashlight'}),
    'The camera couldn’t confirm the full description ‘broken flashlight’. Try a simpler description.');
  assert.equal(say({status:'unsupported_description'}),
    'The camera couldn’t confirm the full description. Try a simpler description.');
  assert.equal(say({status:'unsupported_description',query:'  '}),
    'The camera couldn’t confirm the full description. Try a simpler description.');
  // An unsupported description wins over the other statuses and over a conflicting skill only by status.
  assert.equal(say({status:'unsupported_description',query:'small metal lantern',cross_skill_memory:{label:'bear'}}),
    'The camera saw a closer match for ‘bear’ than for ‘small metal lantern’.');
  // Only the recorded status picks the wording.
  assert.equal(say({status:'refused',query:'small metal lantern'}),'The request was refused.');
  assert.equal(stoppedExplanation({status:'unsupported_description',query:'small metal lantern'}),
    'The camera couldn’t confirm the full description ‘small metal lantern’. Try a simpler description.');
  assert.equal(say({status:'ambiguous',cross_skill_memory:{label:'bear'}}),
    'The camera saw a closer match for ‘bear’ than for the requested object.');
  assert.equal(say({}), 'The request was refused.');
  assert.equal(recognitionSummary(base),null);
  // The view heading already says “Stopped before moving”, so the reason line never repeats it.
  for(const match of [{status:'ambiguous' as const,query:'tiger'},{status:'absent' as const,query:'mug'},
    {status:'unsupported_description' as const,query:'small metal lantern'},{}])
    assert.equal(say(match).includes('Stopped before moving'),false);
});

test('a calibrated refusal says what the camera saw and what to try',()=>{
  const method='calibrated';
  assert.equal(stoppedExplanation({status:'absent',query:'hammer',method,nearest_name:'axe'}),
    'The camera could not find ‘hammer’. The closest object looks more like ‘axe’. Try its everyday name, or move it into clear view.');
  assert.equal(stoppedExplanation({status:'absent',query:'jar',method,nearest_name:null}),
    'The camera could not find ‘jar’. Try its everyday name, or move it into clear view.');
  assert.equal(stoppedExplanation({status:'ambiguous',query:'candle',method,copies:1}),
    'More than one object in view could be ‘candle’. Leave one in view, or ask for a detail that only one of them has.');
  assert.equal(stoppedExplanation({status:'ambiguous',query:'candle',method}),'The camera could not identify a single target.');
});

test('anything that moved, passed, searched or never recorded the step count is not a pre-motion stop',()=>{
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the tiger',
    status:'failed',source:'search',frames:[],commanded_control_steps:0,
    recognition:{status:'ambiguous',query:'tiger',candidates:3},
    progress:{stage:'done',trial:0,budget:48,best:-99},revalidation:{passed:0,total:3}};
  for(const other of [{commanded_control_steps:undefined},{commanded_control_steps:4},{status:'passed' as const},
    {progress:{...run.progress,trial:2}},{frames:[{time:0,phase:'search',progress:0,geoms:[],objects:[]}]}])
    assert.equal(stoppedBeforeMotion({...run,...other}),false,JSON.stringify(other));
  assert.equal(stoppedBeforeMotion({...run,recognition:{status:'absent',query:'tiger',candidates:0}}),true);
  // Old archives keep their earlier wording.
  assert.equal(graspSourceSummary({...run,commanded_control_steps:undefined}),'Searched for a new grasp');
  assert.equal(recognitionSummary({...run,commanded_control_steps:undefined})!.text,'Camera match ambiguous: tiger · 3 depth candidates');
  const contradicted:Run['recognition']={...run.recognition,cross_skill_memory:{label:'lantern'}};
  assert.equal(recognitionSummary({...run,commanded_control_steps:4,recognition:contradicted})!.text,
    'Camera match ambiguous: tiger · 3 depth candidates');
  assert.equal(recognitionSummary({...run,status:'passed',recognition:contradicted})!.text,
    'Camera match ambiguous: tiger · 3 depth candidates');
});

test('a cross-view rival explains the refusal instead of showing OWLv2 selected',()=>{
  const confirmer={model:'OWLv2',status:'selected' as const,confidence:.03,runner_up:.01,margin:.02};
  const recognition={query:'bowl',status:'ambiguous',confirmer,cross_view_rival:{prompt:'cup'}};
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the bowl',
    status:'failed',frames:[],commanded_control_steps:0,recognition,
    progress:{stage:'done',trial:0,budget:48,best:null},revalidation:{passed:0,total:0}};
  assert.deepEqual(recognitionSummary(run),{refused:true,
    text:'The camera found a closer match for ‘cup’ than for ‘bowl’. · OWLv2: not confirmed'});
  assert.equal(recognitionSummary({...run,commanded_control_steps:undefined})!.text,
    'The camera found a closer match for ‘cup’ than for ‘bowl’. · OWLv2: not confirmed');
  for(const status of ['ambiguous','absent','unsupported_description']){
    assert.match(recognitionSummary({...run,recognition:{...recognition,status,cross_view_rival:null}})!.text,
      /OWLv2: not confirmed$/);
  }
  assert.deepEqual(recognitionSummary({...run,status:'passed',recognition:{...recognition,status:'selected'}}),
    {refused:false,text:'Camera match selected: bowl · OWLv2: selected'});
});

test('a detailed memory veto preserves the initial OWLv2 decision without asserting identity',()=>{
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the pitcher',
    status:'failed',frames:[],commanded_control_steps:0,recognition:{query:'pitcher',status:'ambiguous',
      confirmer:{model:'OWLv2',status:'selected',confidence:.013455,runner_up:.002867,margin:.010588},
      cross_skill_memory:{label:'mug',similarity:.834843,margin:.029445,
        reason:'insufficient_siglip_lead',refuted:false}},
    progress:{stage:'done',trial:0,budget:48,best:null},revalidation:{passed:0,total:0}};
  const summary=recognitionSummary(run)!;
  assert.equal(summary.refused,true);
  assert.match(summary.text,/Initial OWLv2 selection: pitcher \(score 0\.013, runner-up 0\.003, margin 0\.011\)/);
  assert.match(summary.text,/Final memory veto: resemblance to saved skill ‘mug’/);
  assert.match(summary.text,/This does not confirm the object’s identity/);
});

test('actual camera matches preserve count, model and legacy status formatting',()=>{
  const run:Run={id:'sample',room:'kitchen',kind:'semantic-lift',task:'Pick up the flashlight',
    status:'passed',frames:[],recognition:{query:'flashlight',candidates:2,model:'SigLIP2'},
    progress:{stage:'done',trial:1,budget:48,best:0},revalidation:{passed:3,total:3}};
  assert.deepEqual(recognitionSummary(run),{refused:false,
    text:'Camera match selected: flashlight · 2 depth candidates · SigLIP2'});
  assert.deepEqual(recognitionSummary({...run,status:'failed',error:'No match.',
    recognition:{status:'absent',query:'flashlight',candidates:0}}),{refused:false,
    text:'Camera match absent: flashlight · 0 depth candidates'});
});

test('camera toggles preserve the exact playback state while paused or running',()=>{
  const paused=updateDiscoveryPlayer(initialDiscoveryPlayer,{type:'scrub',time:1.25});
  assert.equal(paused.camera,'overview');
  const close=updateDiscoveryPlayer(paused,{type:'camera',view:'close-up'});
  assert.equal(close.camera,'close-up');
  assert.equal(close.playback,paused.playback);
  const playing=updateDiscoveryPlayer(close,{type:'resume',end:3});
  assert.equal(updateDiscoveryPlayer(playing,{type:'camera',view:'overview'}).playback,playing.playback);
  assert.ok(manipulationCamera('overview','left').eye[1]>.86);
  assert.ok(manipulationCamera('overview','right').eye[1]<.86);
});

test('legacy camera-stop recordings are replayable without marking the run qualified',()=>{
  const frames=[0,.05,.075].map(time=>({time,phase:'control',progress:time/.075,geoms:[],objects:[]}));
  const run:Run={id:'blind',room:'kitchen',task:'Pick up the unfamiliar object',status:'failed',
    kind:'manipulation',failure_code:'blind',evidence:{partial:true} as Evidence,frames,
    progress:{stage:'blind',trial:0,budget:48,best:null},revalidation:{passed:0,total:3}};
  assert.equal(canReplay(run,-1),true);
  assert.equal(canReplay({...run,frames:frames.slice(0,1)},-1),false);
  assert.equal(canReplay({...run,failure_code:null},-1),false);
});

test('scrub and replay reach a terminal frame between 20 Hz samples',()=>{
  const frames=[0,.05,.10,.115].map(time=>({time,phase:'control',progress:0,geoms:[],objects:[]}));
  const last=frames.length-1, end=frameTime(frames,last);
  const scrubbed=updatePlayback(initialPlayback,{type:'scrub',time:end});
  assert.equal(frameIndex(frames,scrubbed.time),last);
  const replay=updatePlayback(initialPlayback,{type:'replay'});
  const finished=updatePlayback(replay,{type:'tick',epoch:replay.epoch,elapsed:.12,end});
  assert.equal(finished.playing,false);
  assert.equal(finished.time,.115);
  assert.equal(frameIndex(frames,finished.time),last);
});

test('manipulation drafts use cupboard and lift help rather than push board bounds',()=>{
  assert.ok(isManipulationTask('Open the cupboard and pick up unfamiliar object 314 inside'));
  assert.ok(isManipulationTask('  Pick up unfamiliar object 314'));
  assert.ok(!isManipulationTask('Push the red block to (0.90, -0.33)'));
});

test('manipulation evidence labels measured units and only the requested goals',()=>{
  const evidence:Evidence={door_angle_max_deg:64.54,door_angle_final_deg:60,handle_contact_s:.451,lift_height_max:.122,
    lift_sustained_s:.513,bilateral_contact_s:.71,unsupported_s:.62,finger_force:{left:{min:1,mean:4},right:{min:2,mean:5}},
    object:{shape:'capsule',size:[.03,.02],mass:.105},hinge:{side:'left',damping:.1,friction:.04}};
  assert.deepEqual(evidenceRows(evidence,[{type:'open'}]),[
    ['Door angle','60.0° final · 64.5° max'],['Handle contact','0.45 s'],
    ['Hinge','left · damping 0.100 · friction 0.040'],
  ]);
  assert.deepEqual(evidenceRows(evidence,[{type:'lift'}]).slice(0,2),[
    ['Object','capsule · 105 g'],['Lift','12.2 cm max · 0.51 s sustained'],
  ]);
});

test('unverified saved runs keep telemetry without rendering an empty object',()=>{
  const evidence:Evidence={object:{},lift_height_max:0,lift_sustained_s:0,
    bilateral_contact_s:0,unsupported_s:0,finger_force:{left:{min:0,mean:0},right:{min:0,mean:0}}};
  assert.deepEqual(evidenceRows(evidence,[{type:'lift'}]),[
    ['Lift','0.0 cm max · 0.00 s sustained'],
    ['Bilateral / unsupported','0.00 s / 0.00 s'],
    ['Finger forces (min / mean)','Left 0.0 / 0.0 N · right 0.0 / 0.0 N'],
  ]);
});

test('unassociated lifts show unknown for old placeholder zeros and new null measurements',()=>{
  const legacy:Evidence={association_unverified:true,object:{},lift_height_max:0,lift_sustained_s:0,
    bilateral_contact_s:0,unsupported_s:0,finger_force:{left:{min:0,mean:0},right:{min:0,mean:0}}};
  const live:Evidence={association_unverified:true,object:{},lift_height_max:null,lift_sustained_s:null,
    bilateral_contact_s:null,unsupported_s:null,finger_force:null};
  for(const evidence of [legacy,live]){
    assert.deepEqual(evidenceRows(evidence,[{type:'lift'}]),[
      ['Lift','Not measured'],['Bilateral / unsupported','Not measured'],
      ['Finger forces (min / mean)','Not measured'],
    ]);
  }
});

test('legacy evidence without geometry or force still shows recorded lift',()=>{
  assert.deepEqual(evidenceRows({lift_height_max:.05,lift_sustained_s:0},[{type:'lift'}]),[
    ['Lift','5.0 cm max · 0.00 s sustained'],
  ]);
  assert.deepEqual(evidenceRows({object:{size:[]},hinge:{}},[{type:'open'},{type:'lift'}]),[]);
});

test('partial API evidence shows recorded fixture data without requiring object geometry',()=>{
  const evidence:Evidence={partial:true,object:null,selected_object:'fixture-1',
    distractor_max_motion_m:0,finger_force:{left:{min:0}}};
  assert.deepEqual(evidenceRows(evidence,[{type:'lift'}]),[['Maximum distractor motion','0.0 mm']]);
});

test('complete verified lift evidence retains the existing labels, order and units',()=>{
  const evidence:Evidence={object:{},selected_object:'fixture-1',selected_fixture_category:'apple',identity_verified:true,
    lift_height_max:.122,lift_sustained_s:.513,bilateral_contact_s:.71,unsupported_s:.62,
    finger_force:{left:{min:1,mean:4},right:{min:2,mean:5}},distractor_max_motion_m:.002};
  assert.deepEqual(evidenceRows(evidence,[{type:'lift'}]),[
    ['Lifted fixture','apple · identity verified'],
    ['Lift','12.2 cm max · 0.51 s sustained'],
    ['Bilateral / unsupported','0.71 s / 0.62 s'],
    ['Finger forces (min / mean)','Left 1.0 / 4.0 N · right 2.0 / 5.0 N'],
    ['Maximum distractor motion','2.0 mm'],
  ]);
});

test('parsed goals place tolerance rings at exact world XY and outline the target region',()=>{
  assert.deepEqual(goalMarkers([
    {kind:'at',obj:'red',xy:[.86,-.33],tol:.042},
    {kind:'at',obj:'blue',xy:[1.3,-.36],tol:.03},
    {kind:'in_region',obj:'puck',rect:[.67,.49,1.04,.71]},
    {kind:'left_of',a:'red',b:'blue'},
    {kind:'at',xy:[0,0]},
  ]),{rings:[{x:.86,y:-.33,radius:.042},{x:1.3,y:-.36,radius:.03}],regions:[[.67,.49,1.04,.71]]});
  assert.deepEqual(goalMarkers(),{rings:[],regions:[]});
});

test('task help uses the current room bounds, object names and region vocabulary',()=>{
  const help=taskHelp({name:'workshop',surface:[.52,.12,1.34,.78],objects:[{name:'puck'}],
    regions:[['bin',[.67,.49,1.04,.71]]],obstacles:[[[.69,.425,.88,.46],.065]]});
  assert.equal(help.objects,'puck');
  assert.equal(help.bounds,'X 0.52 to 1.34 m; Y 0.12 to 0.78 m');
  assert.ok(help.patterns.includes('Push A into the bin'));
  assert.ok(help.patterns.includes('Add “past the rail”'));
  assert.ok(help.patterns.includes('Separate A and B by at least d m'));
});

test('run links restore the room and only accept server-issued ID shapes',()=>{
  const id='a123456789abcdef01234567';
  assert.deepEqual(discoveryLocation(discoveryUrl('studio',id).slice(1)),{room:'studio',run:id});
  assert.deepEqual(discoveryLocation('?view=discover&room=other&run=../foo'),{room:'kitchen',run:undefined});
});

test('editing a verified task clears its run link, frames and playback before submission',()=>{
  const task='Push the red block to (1.12, -0.19)';
  const previous={id:'a123456789abcdef01234567',run:{status:'passed',frames:[{}]},playing:true,time:.5};
  const edited={...previous,...draft('kitchen',task)};
  assert.equal(edited.task,task);
  assert.equal(edited.run,null);
  assert.equal(edited.id,undefined);
  assert.equal(edited.playing,false);
  assert.equal(edited.time,0);
  assert.equal(discoveryLocation(edited.url.split('?')[1]).run,undefined);
});

test('resume keeps the paused timeline position and completed replay restarts',()=>{
  assert.equal(playbackStart(.75,1),.75);
  assert.equal(playbackStart(1,1),0);
});

test('interrupted replay starts and restarts at the first retained timestamp',()=>{
  const start=4.4, end=29.8;
  const playing=updatePlayback(initialPlayback,{type:'replay',start});
  assert.equal(playing.time,start);
  const advanced=updatePlayback(playing,{type:'tick',epoch:playing.epoch,elapsed:.5,end});
  assert.equal(advanced.time,start+.5);
  const paused=updatePlayback(advanced,{type:'pause'});
  assert.equal(updatePlayback(paused,{type:'resume',end}).origin,start+.5);
  assert.equal(updatePlayback(paused,{type:'replay',start}).origin,start);
  assert.equal(updatePlayback(paused,{type:'replay'}).origin,0);
});

test('pause, scrub and resume start the clock at the scrubbed position',()=>{
  const end=2;
  const playing=updatePlayback(initialPlayback,{type:'replay'});
  const advanced=updatePlayback(playing,{type:'tick',epoch:playing.epoch,elapsed:.25,end});
  const paused=updatePlayback(advanced,{type:'pause'});
  const scrubbed=updatePlayback(paused,{type:'scrub',time:1.25});
  const resumed=updatePlayback(scrubbed,{type:'resume',end});
  assert.equal(resumed.time,1.25);
  assert.equal(updatePlayback(resumed,{type:'tick',epoch:playing.epoch,elapsed:.75,end}).time,1.25);
  assert.equal(updatePlayback(resumed,{type:'tick',epoch:resumed.epoch,elapsed:.25,end}).time,1.5);
  assert.equal(updatePlayback(paused,{type:'scrub',time:0}).started,true);
});

test('scrub selects the last recorded sample at or before the cursor',()=>{
  const frames:DiscoveryFrame[]=[0,.05,.1].map(time=>({time,phase:'control',progress:0,geoms:[],objects:[]}));
  assert.equal(frameIndex([],0),-1);
  assert.equal(frameIndex(frames,-1),0);
  assert.equal(frameIndex(frames,.075),1);
  assert.equal(frameIndex(frames,.1),2);
  assert.equal(frameIndex(frames,5),2);
});

const ID='a123456789abcdef01234567';
type Seen={label:string;state:string;visible_px?:number;confidence?:number};
const stored=(k:number,t:number,estimates:Seen[]=[],extra:object={})=>({k,t,phase:'search',blind:false,estimates,...extra});
const runOf=(frames:object[],perception:object={})=>({id:ID,camera:{frames,stride:2,stored:frames.length},perception});
const decision=(time:number,status:Decision['status']):Decision=>({k:Math.round(time*20),time,status,visible:status==='visible',
  image:`/${time}.png`,depth:`/${time}-depth.png`});

test('the camera record is read from a run and older archives without one stay as they were',()=>{
  assert.equal(cameraTrace(null),null);
  assert.equal(cameraTrace({id:ID}),null);
  assert.equal(cameraTrace({id:ID,camera:{decisions:[]}}),null);
  assert.equal(cameraTrace(runOf([])),null);
  assert.equal(cameraTrace(runOf([{t:0},{k:1.5,t:0},{k:2,t:NaN}])),null);
  const trace=cameraTrace(runOf([
    stored(4,1,[{label:'door',state:'lost',visible_px:0},{label:'ghost',state:'guessing'}]),
    stored(0,0,[{label:'red block',state:'tracked',visible_px:412,confidence:.93}]),
    stored(2,.5,[],{blind:true}),
  ],{blind:false,blind_reason:null,max_coast_frames:3,first_seen_s:{object:2.1,handle:'soon'}}))!;
  assert.deepEqual(trace.decisions.map(d=>[d.k,d.time,d.status,d.visible]),[[0,0,'visible',true],[2,.5,'lost',false],[4,1,'occluded',false]]);
  assert.equal(trace.decisions[0].image,`/api/training/discovery/${ID}/camera/0?channel=rgb`);
  assert.equal(trace.decisions[0].depth,`/api/training/discovery/${ID}/camera/0?channel=depth`);
  assert.equal(trace.stride,2);
  assert.equal(trace.stored,3);
  assert.equal(trace.blind,false);
  assert.deepEqual(trace.decisions[0].estimates,[{label:'red block',state:'tracked',visiblePx:412,confidence:.93}]);
  // A state the page does not know is not shown as a tracked object.
  assert.deepEqual(trace.decisions[2].estimates,[{label:'door',state:'lost',visiblePx:0,confidence:undefined}]);
  assert.equal(trace.decisions[2].reason,'door: lost');
  assert.equal(trace.decisions[1].reason,undefined);
  assert.equal(trace.decisions[0].phase,'search');
  assert.deepEqual(trace.perception,{blind:false,blindReason:undefined,maxCoastFrames:3,firstSeen:{object:2.1}});
});

test('a blind run does not erase earlier visibility and the stopped frame reports track loss until depth is checked',()=>{
  const seen=[{label:'handle',state:'tracked',visible_px:80}];
  const whole=cameraTrace(runOf([stored(0,0,seen),stored(2,.1,seen)],{blind:true,blind_reason:'camera disconnected'}))!;
  assert.ok(whole.blind);
  assert.deepEqual(whole.decisions.map(d=>d.status),['visible','visible']);
  assert.equal(whole.perception?.blindReason,'camera disconnected');
  const frames=cameraTrace(runOf([stored(0,0,seen,{blind:true}),stored(2,.1,seen),stored(4,.2,[{label:'handle',state:'coasting'}]),
    stored(6,.3,[{label:'handle',state:'unseen'},{label:'object',state:'tracked'}]),stored(8,.4)]))!;
  assert.deepEqual(frames.decisions.map(d=>d.status),['lost','visible','occluded','visible','unknown']);
  assert.equal(frames.decisions[2].reason,'handle: coasting');
  // With no estimates at all there is nothing to say, and that is not reported as occluded.
  assert.equal(frames.decisions[4].estimates,undefined);
});

test('the feed follows the playhead to the latest stored frame at or before it',()=>{
  const decisions=[decision(0,'visible'),decision(.5,'occluded'),decision(1,'blackout'),decision(2,'visible')];
  assert.equal(decisionAt([],1),-1);
  assert.equal(decisionAt(decisions,-1),-1);
  assert.equal(decisionAt(decisions,0),0);
  assert.equal(decisionAt(decisions,.49),0);
  assert.equal(decisionAt(decisions,.5),1);
  assert.equal(decisionAt(decisions,1.5),2);
  assert.equal(decisionAt(decisions,99),3);
});

test('scrubbing to 2.8 selects a sample whose simulation timestamp is slightly above 2.8',()=>{
  const decisions=[decision(2.4,'visible'),decision(2.8000000000000016,'visible')];
  assert.equal(decisionAt(decisions,2.8),1);
  assert.equal(decisionAt(decisions,2.799999),0);
  assert.equal(decisionAt(decisions.slice(1),2.8),0);
});

test('visibility runs, summary and evidence rows count what the camera actually saw',()=>{
  const decisions=[decision(0,'visible'),decision(.1,'visible'),decision(.2,'blackout'),decision(.3,'blackout'),
    decision(.4,'visible'),decision(.5,'unknown'),decision(.6,'blackout'),decision(.7,'occluded')];
  assert.deepEqual(statusRuns(decisions).map(run=>[run.status,run.start,run.end,run.count]),[
    ['visible',0,.1,2],['blackout',.2,.3,2],['visible',.4,.4,1],['unknown',.5,.5,1],['blackout',.6,.6,1],['occluded',.7,.7,1]]);
  const summary=cameraSummary(decisions);
  assert.equal(summary.total,8);
  assert.deepEqual([summary.visible,summary.occluded,summary.blackout,summary.unknown],[3,1,3,1]);
  assert.equal(summary.visibleFraction,3/8);
  assert.equal(summary.blackoutRuns,2);
  // With no stated rate a single frame lasts the average spacing, here 0.10 s.
  assert.ok(Math.abs(summary.longestBlackoutS-.2)<1e-9);
  assert.ok(Math.abs(summary.spanS-.7)<1e-9);
  const trace=cameraTrace({...runOf([stored(0,0),stored(2,.7)],{first_seen_s:{object:2.1,door:1.5},max_coast_frames:3}),
    observation:{mode:'camera',camera:{mount:'pelvis',width:160,height:120,rate_hz:20,fx:128,fy:128,cx:79.5,cy:59.5}}})!;
  // The camera rate gives the length of a single stored frame, here 0.05 s.
  assert.deepEqual(trace.camera,{width:160,height:120,rateHz:20,mount:'pelvis'});
  const rows=cameraRows({...trace,decisions});
  assert.deepEqual(rows.slice(0,4),[
    ['Sampled frames','8 frames over 0.70 s · every 2nd camera frame'],
    ['Visible','38% of frames'],['Occluded','1 frame'],['Camera black','3 frames in 2 outages · longest 0.15 s']]);
  assert.deepEqual(rows.slice(4),[['Tracking lost','0 frames'],['First seen','door at 1.50 s · object at 2.10 s'],['Coasting limit','3 frames without sight']]);
  assert.deepEqual(cameraRows({...trace,decisions:[]}),[]);
  assert.equal(cameraSummary([]).visibleFraction,0);
  assert.equal(visibilityLabel('blackout'),'Camera black');
});

test('camera backdrop summary and evidence distinguish recorded sources and legacy runs',()=>{
  const labels={
    registered_scan:'Registered Rustic kitchen scan',
    missing_scan:'Kitchen scan missing',
    mismatched_scan:'Kitchen scan does not match the registered sample',
    corrupt_scan:'Kitchen scan corrupt or unreadable',
    synthetic_override:'Sample-free camera test',
    legacy_unrecorded:'Legacy run — camera backdrop not recorded',
  };
  for(const [status,label] of Object.entries(labels)){
    const fallback=['missing_scan','corrupt_scan'].includes(status);
    const b={status,registered_kitchen:status==='registered_scan',fallback,
      sample_free:['missing_scan','synthetic_override'].includes(status)};
    const run={...runOf([stored(0,0)]),room:'kitchen' as const,
      ...(status==='legacy_unrecorded'?{}:status==='registered_scan'?{camera_backdrop:b}:{observation:{backdrop:b}})};
    assert.equal(cameraBackdrop(run)?.status,status);
    const summary=label+(fallback?' · simulated backdrop fallback':'');
    assert.equal(cameraBackdropSummary(run),summary);
    assert.deepEqual(cameraRows(cameraTrace(run)!).find(row=>row[0]==='Camera backdrop'),['Camera backdrop',summary]);
  }
  assert.equal(cameraBackdrop({room:'kitchen',status:'refine'}),undefined);
  assert.equal(cameraBackdropSummary({room:'workshop'}),undefined);
  assert.equal(cameraBackdropSummary({observation:{backdrop:{status:42}}}),undefined);
});

test('the status strip keeps its cells readable by taking the worst status in each group',()=>{
  const many=Array.from({length:300},(_,i)=>decision(i*.05,i===150?'blackout':'visible'));
  assert.equal(statusBuckets(many).length,120);
  const worst=statusBuckets(many).find(bucket=>bucket.status==='blackout')!;
  assert.ok(worst.start<=7.5&&worst.end>=7.5);
  assert.equal(statusBuckets(many).reduce((sum,bucket)=>sum+bucket.count,0),300);
  const few=[decision(0,'visible'),decision(1,'occluded')];
  assert.deepEqual(statusBuckets(few).map(bucket=>[bucket.status,bucket.start,bucket.end]),[['visible',0,0],['occluded',1,1]]);
  assert.equal(statusBuckets([]).length,0);
});

test('a measured room suggests one request of each kind that works and gives each reason once',()=>{
  const row=(action:RoomAction['action'],text:string,reason:string|null=null):RoomAction=>({action,target:'mug',text,ready:!reason,code:reason&&'x',reason});
  const actions=[row('lift','Pick up the mug'),row('lift','Pick up the cup'),row('on','Put the mug on the cup','Too small.'),row('on','Put the cup on the mug','Too small.'),row('open','Open the unit door')];
  assert.deepEqual(suggestActions(actions,['Push the mug 10 cm back','Push the cup 10 cm back']),['Pick up the mug','Open the unit door','Push the mug 10 cm back']);
  assert.deepEqual(refusedActions(actions),[{reason:'Too small.',texts:['Put the mug on the cup','Put the cup on the mug']}]);
  const untried={...row('lift','Pick up the jug'),tried:false};
  assert.deepEqual(suggestActions([untried,...actions])[0],'Pick up the mug');
  assert.deepEqual(refusedActions([untried]),[]);
  assert.deepEqual(suggestActions(),[]);
});

test('a measured door is watched from the side of its handle',()=>{
  const left=doorCamera([0,0,1],[0,-.4,1],[.8,0,.8]),right=doorCamera([0,0,1],[0,.4,1],[.8,0,.8]);
  assert.ok(left.eye[1]>1&&right.eye[1]<-1);
  for(const {eye} of [left,right])assert.ok(eye[0]>.5);
});
