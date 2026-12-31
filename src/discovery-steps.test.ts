import assert from 'node:assert/strict';
import test from 'node:test';
import { addRecent, parseRecent, recentVerdict } from './ui/recent';
import { interruptedSteps, isStepsTask, stepStatus, stopText, type Step } from './discovery-steps';
import { canReplay, graspSourceSummary, stepsSummary, type Run } from './discovery-player';

const step=(state:Step['state'],tries=1):Step=>({text:'Move the cup back',state,tries});

test('interrupted chores count only completed checks and retain the interruption across reloads',()=>{
  const run:Run={id:'a'.repeat(24),room:'sequence-demo',task:'x',kind:'steps',status:'failed',steps:[],frames:[],
    failure_code:'timeout',progress:{trial:2,budget:2,stage:'done',best:null},
    revalidation:{passed:1,total:3,cases:[{success:true,mode:'frozen'}]}};
  assert.deepEqual(interruptedSteps(run),{heading:'Time limit reached',checks:'1 of 3 unseen-start checks finished. 1 passed.'});
  for(const code of ['cancelled','interrupted','worker_failed']){
    assert.equal(interruptedSteps({...run,failure_code:code,revalidation:{passed:0,total:3}})?.checks,'No unseen-start checks finished.');
  }
  const recent=parseRecent(JSON.stringify(addRecent([],run,42)));
  assert.equal(recentVerdict(recent[0]),'Interrupted');
  const failed={...run,failure_code:'held_starts_failed'};
  assert.equal(interruptedSteps(failed),null);
  assert.equal(recentVerdict(addRecent(recent,failed,43)[0]),'1/3 unseen starts');
});

test('requests with several steps or a named place use the step planner',()=>{
  for(const text of ['Pick up the blue mug, place it beside the sink, then bring the sponge to the table.',
    'Put the avocado beside the water bottle, then move the water bottle back','put the cup on the book',
    'Move the cup to the left. Then move the lemon forward','pick up the cup and put it on the book','place the lemon next to the cup',
    'Push the cup to the left','push the cup forward, then put the lemon on the book'])
    assert.equal(isStepsTask(text),true,text);
  for(const text of ['','Pick up the avocado','Move the avocado to the left','Push the red block to (0.95, -0.34) and push the blue block to (1, 0)',
    'Put the red block left of the blue block by 0.1 m','Push the puck into the bin past the rail','Push the cylinder into the marked zone and put the box right of the cylinder by 0.12 m','Push the red block to the left',
    'Open the cupboard to 55 degrees and pick up the object inside','Pick up the cup on the counter'])
    assert.equal(isStepsTask(text),false,text);
});

test('each step says its state in words',()=>{
  assert.equal(stepStatus(step('verified'),true),'Done and checked by the camera');
  assert.match(stepStatus(step('verified',0),true),/already so/);
  assert.match(stepStatus(step('verified',2),true),/took 2 tries/);
  assert.match(stepStatus({...step('running'),how:'pushed'},false),/by pushing, because no lift was possible/);
  assert.doesNotMatch(stepStatus(step('running'),false),/pushing/);
  assert.equal(stepStatus(step('running'),false),'Doing this now');
  assert.equal(stepStatus(step('running'),true),'Not confirmed');
  assert.equal(stepStatus(step('failed',2),true),'Stopped here · try 2');
  assert.equal(stepStatus(step('pending',0),false),'Waiting');
  assert.equal(stepStatus(step('pending',0),true),'Not started');
});

test('a stop names its step, and a request refused as a whole does not invent one',()=>{
  const steps=[step('verified'),step('failed')];
  assert.equal(stopText(steps,{code:'target_lost',reason:'I lost it.',step:2}),'Step 2 of 2: I lost it.');
  assert.equal(stopText(steps,{code:'absent',reason:'I cannot see a cup.',step:null}),'I cannot see a cup.');
  assert.equal(stopText(steps,null),null);
});

test('a run of steps counts only verified steps, and a failed one can still be replayed',()=>{
  const run={id:'a'.repeat(24),room:'kitchen',task:'x',status:'failed',kind:'steps',controller:'steps',frames:[{},{}],steps:[step('verified'),step('running')],
    progress:{trial:2,budget:2,stage:'done',best:null},revalidation:{passed:0,total:3}} as unknown as Run;
  assert.equal(stepsSummary(run),'1 of 2 steps done here');
  assert.equal(graspSourceSummary({...run,source:'vision_policy'}),undefined);
  assert.equal(graspSourceSummary({...run,status:'passed',source:'vision_policy'}),'Sequence saved for this room');
  assert.equal(graspSourceSummary({...run,status:'passed',source:'saved_policy'}),'Reused the saved sequence');
  assert.equal(canReplay(run,-1),true);
  const checking={...run,status:'refine',progress:{...run.progress,stage:'revalidate'}} as Run;
  assert.equal(canReplay(checking,-1),true);
  assert.equal(canReplay({...checking,frames:run.frames.slice(0,1)},-1),false);
  assert.equal(canReplay({...checking,progress:{...checking.progress,stage:'policy'}},-1),false);
  assert.equal(stepsSummary({...run,status:'refine',progress:{...run.progress,stage:'policy',phase:'lift'}}),'Step 2 of 2 · lifting');
  assert.equal(stepsSummary({...run,status:'refine',progress:{...run.progress,stage:'policy',trial:1,phase:'retreat'}}),'Step 2 of 2 · checking the grasp');
  assert.match(stepsSummary({...run,status:'refine',progress:{...run.progress,stage:'look'}})!,/Nothing moves until/);
});
