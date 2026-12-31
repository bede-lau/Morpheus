import assert from 'node:assert/strict';
import test from 'node:test';
import { repeatAction } from './ui/action-guard';

test('a second single tap cannot cancel a job that just replaced its start or resume button',()=>{
  const first={timeStamp:1000,clientX:90,clientY:470};
  const tap={...first,timeStamp:1195,detail:1};
  assert.ok(repeatAction(first,tap,true));
  assert.ok(repeatAction(first,{...tap,clientX:97,clientY:465},true));
  assert.ok(!repeatAction(first,tap,false));
  assert.ok(!repeatAction(null,tap,true));
  assert.ok(!repeatAction(first,{...tap,timeStamp:1400},true));
  assert.ok(!repeatAction(first,{...tap,clientX:130},true));
  assert.ok(!repeatAction(first,{...tap,detail:0},true));
  assert.ok(repeatAction(first,{...tap,detail:2},false));
});
