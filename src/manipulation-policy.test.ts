import assert from 'node:assert/strict';
import test from 'node:test';
import {evidenceRows,graspSourceSummary,isPlacementTask,policySummary,type Run} from './discovery-player';

const run=(value:Partial<Run>):Run=>({id:'a',room:'kitchen',task:'Pick up the cup',status:'passed',frames:[],controller:'vision',
  progress:{trial:1,budget:4,stage:'done',best:null},revalidation:{passed:3,total:3},...value});

test('placement requests need an object and a direction',()=>{
  for(const text of ['Move the cup to the left','put the red cup on the right side.','Pick up the cup and put it to the left','Move the lemon forward'])
    assert.equal(isPlacementTask(text),true,text);
  for(const text of ['Pick up the cup','Move left','Push the red block to (0.95, -0.34)','Put the red block left of the blue block by 0.2 m','Open the cupboard'])
    assert.equal(isPlacementTask(text),false,text);
});

test('policy progress names the current phase and never counts trials',()=>{
  assert.equal(policySummary(run({controller:'search'})),null);
  assert.equal(policySummary(run({status:'refine',progress:{trial:0,budget:4,stage:'search',best:null}})),'Looking for the object');
  assert.equal(policySummary(run({status:'refine',progress:{trial:2,budget:4,stage:'policy',best:null,phase:'lift'}})),'Lifting · attempt 2');
  assert.equal(policySummary(run({status:'refine',progress:{trial:1,budget:4,stage:'revalidate',best:null}})),'Checking the skill from unseen starts');
  assert.equal(policySummary(run({attempts:[{},{}],recoveries:[{kind:'slipped'}]})),'2 grasp attempts · 1 slipped');
  assert.equal(policySummary(run({attempts:[]})),'No grasp attempted');
});

test('the grasp source separates a fresh grasp from a saved skill',()=>{
  const commanded={commanded_control_steps:600};
  assert.match(graspSourceSummary(run({...commanded,source:'vision_policy'}))!,/from the camera, without trial runs/);
  assert.match(graspSourceSummary(run({...commanded,source:'vision_policy',reuse_skip_reason:'slipped'}))!,/saved skill didn't work/);
  assert.match(graspSourceSummary(run({...commanded,source:'saved_policy'}))!,/^Reused the saved skill/);
  assert.match(graspSourceSummary(run({...commanded,source:'saved_policy',status:'failed',failure_code:'slip'}))!,/^Tried the saved skill/);
});

test('placement evidence reports distance and release',()=>{
  const rows=evidenceRows({place_distance_m:.104,released:true},[{type:'lift'},{type:'place'}]);
  assert.deepEqual(rows.find(([label])=>label==='Placed'),['Placed','10.4 cm that way · released']);
});
