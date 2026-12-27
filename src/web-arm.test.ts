import test from 'node:test';
import assert from 'node:assert/strict';
import {acceptsTask,pairing} from './web-arm/session';
import {createTable,random} from './web-arm/table';
import {Network,trial} from './web-arm/ppo';

test('web training only accepts the supported tabletop task',()=>{
  assert.ok(acceptsTask('Pick up a cube and place it in a bowl.'));
  assert.ok(acceptsTask('Please lift the orange block then put it into the blue bowl!'));
  for(const task of ['do not pick up the cube and put it in the bowl','pick up two cubes','open the door','pick up the cube and put it in the bowl and go home']){
    assert.equal(acceptsTask(task),false);
  }
});

test('pairing cannot send an access token to an arbitrary destination',()=>{
  const token='1'.repeat(64);
  assert.deepEqual(pairing('#pair=12345.'+token+'.cuda'),{endpoint:'http://127.0.0.1:12345/api/training',token,device:'cuda'});
  for(const port of ['example.org','99999','22','1234@remote','-12'])assert.equal(pairing('#pair='+port+'.'+token+'.modal'),undefined);
  assert.equal(pairing('#pair=12345.short.cpu'),undefined);
});

test('portable PPO weights round trip and malformed or camera policies are rejected',()=>{
  const actor=new Network(random(3)), copy=new Network(random(7));
  const initial=actor.export();
  copy.load(JSON.parse(JSON.stringify(initial)));
  assert.deepEqual(copy.export(),initial);
  assert.throws(()=>copy.load({...initial,sensor:'camera'}));
  assert.throws(()=>copy.load({...initial,weights:{}}));
  initial.weights['4.bias'][0]=NaN;
  assert.throws(()=>copy.load(initial));
});

test('browser MuJoCo loads the arm, resets reproducibly and cannot place with open jaws',async()=>{
  const sim=await createTable();
  try{
    const actor=new Network(random(31));
    const first=trial(sim,actor,1234,true);
    assert.equal(sim.frames().length,186);
    assert.ok(sim.frames().every(frame=>frame.length===14&&frame.every(Number.isFinite)));
    assert.deepEqual(trial(sim,actor,1234),first);
    assert.notDeepEqual(trial(sim,actor,1235).bowl,first.bowl);
    sim.reset(42);
    sim.step(0,0);sim.step(1,1);sim.step(2,0);
    assert.equal(sim.result().placed,false);
  }finally{sim.dispose();}
});
