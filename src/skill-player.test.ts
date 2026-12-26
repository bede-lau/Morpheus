import assert from 'node:assert/strict';
import { test } from 'node:test';
import { skillDestination, skillStageLabels, parseSkill, sampleSkill, skillStage, skillSeries, skillTrials, skillLimit, skillPhaseLabel, skillReplayable, skillValidations, toThreeQuaternion, type Skill, type SkillFrame } from './skill-player';

const frames:SkillFrame[]=[0,.5,1].map((time,i)=>({time,phase:['approach','lift','place'][i],bowl:[1,2,.7+i*.2],quat:[0,0,0,1]}));
const skill:Skill={target:[1,2,.67],frames};
const set:SkillFrame={time:2,phase:'carry',bowl:[2,2,.67],quat:[0,0,0,1]};

test('a malformed skill payload is ignored so normal training stays in charge',()=>{
  assert.equal(parseSkill(null),null);
  assert.equal(parseSkill({frames:[{time:0,bowl:[0,0,0]}]}),null);
  // While learning the poll carries a frame count and the goal; nothing is replayable yet.
  const learning=parseSkill({goal:{target:[1,2,.67]},frames:0,evaluations:3,budget:24,history:[{success:true,score:1}]})!;
  assert.equal(skillReplayable(learning),false);
  assert.deepEqual(skillValidations(parseSkill({target:[1,2,.67],frames:[],validations:[{success:true},{success:false}]})),[true,false]);
  assert.equal(parseSkill({frames:[{time:0,bowl:[0,0,0]}]}),null);
  const parsed=parseSkill({target:[1,2,.67],frames:[{time:1,bowl:[1,2,.7]},{time:0,bowl:[1,2,.7]},{geoms:[{type:'box',pos:[0,0,0],quat:[0,0,0,1]}]}]});
  assert.equal(parsed!.frames.length,2);
  assert.equal(parsed!.frames[0].time,0);
  assert.deepEqual(parsed!.frames[0].quat,[1,0,0,0]);
});

test('recorded G1 body rotations convert from MuJoCo wxyz to Three xyzw',()=>{
  const half=Math.SQRT1_2;
  const parsed=parseSkill({target:[2.49,2.91,.85],frames:[
    {time:0,bowl:[1.238,.472,.645],geoms:[{type:'mesh',mesh:'pelvis',pos:[1.87,.472,.848],quat:[half,0,0,half]}]},
    {time:.05,bowl:[1.238,.472,.645],geoms:[{type:'mesh',mesh:'pelvis',pos:[1.87,.472,.848],quat:[-half,0,0,-half]}]},
  ]})!;
  const frame=sampleSkill(parsed.frames,.025)!;
  assert.deepEqual(toThreeQuaternion(frame.quat),[0,0,0,1]);
  const body=frame.geoms![0];
  assert.equal(body.mesh,'pelvis');
  const [x,y,z,w]=toThreeQuaternion(body.quat);
  assert.equal(x,0);
  assert.equal(y,0);
  assert.ok(Math.abs(1-2*z*z)<1e-12);
  assert.ok(Math.abs(2*w*z-1)<1e-12); // positive 90° about Z rotates +X to +Y
});

test('sampling interpolates bowl poses between 20 Hz recordings and clamps to the ends',()=>{
  assert.deepEqual(sampleSkill(frames,-1)!.bowl,[1,2,.7]);
  assert.ok(Math.abs(sampleSkill(frames,.25)!.bowl[2]-.8)<1e-9);
  assert.equal(sampleSkill(frames,.25)!.phase,'approach');
  assert.deepEqual(sampleSkill(frames,9)!.bowl,[1,2,1.1]);
  assert.equal(sampleSkill([],0),null);
});

test('stages follow bowl height and travel, and only place once the recording ends',()=>{
  assert.equal(skillStage(frames[0],skill),0);
  assert.equal(skillStage(frames[2],skill),1);
  assert.equal(skillStage(set,skill),2);
  assert.equal(skillStage(set,skill,true),3);
});

test('trial history yields a learning curve, outcomes and a planned limit',()=>{
  const learned:Skill={...skill,history:[{episode:1,reward:-3,success:false},{episode:2,reward:1.5,success:true}],params:{episodes:4,lr:.001}};
  assert.deepEqual(skillSeries(learned),{key:'reward',values:[-3,1.5]});
  assert.deepEqual(skillTrials(learned),{total:2,passed:1});
  assert.deepEqual(skillTrials({...learned,history:[{reward:-1},{reward:2}]}),{total:2,passed:1});
  assert.equal(skillLimit(learned),4);
  assert.equal(skillLimit({...learned,params:{lr:.001}}),null);
  assert.equal(skillSeries(skill),null);
});

test('recorded phases read as sentences and unknown names are only tidied',()=>{
  assert.equal(skillPhaseLabel('approach_bowl'),'Reaching for the bowl');
  assert.equal(skillPhaseLabel('LIFT'),'Lifting the bowl');
  assert.equal(skillPhaseLabel('transport'),'Carrying the bowl to the oven');
  assert.equal(skillPhaseLabel('wobble_check'),'wobble check');
  assert.equal(skillPhaseLabel('PLACE','Searching','sink'),'Lowering the bowl onto the sink');
  assert.equal(skillPhaseLabel('','Searching'),'Searching');
});

test('the destination comes from the request or the skill record',()=>{
  assert.equal(skillDestination('Pick up the bowl and move it to the oven'),'oven');
  assert.equal(skillDestination('carry the bowl onto the counter'),'counter');
  assert.equal(skillDestination('Pick up the bowl'),null);
  assert.deepEqual(skillStageLabels('sink')[3],['place','Set it on the sink landing']);
});
