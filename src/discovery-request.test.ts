import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { choreRequestAllowed, request, ServiceDown, verifyChoreResponse, watchDiscoveryRun } from './discovery-request';
import { CHORE_TASK, choreLaunch } from './hosted';

test('hosted Chore accepts only scene, plan, explicit G1 launch, replay and cancel',()=>{
  const path='/'+ '1'.repeat(24);
  const post=(body:unknown)=>({method:'POST',body:JSON.stringify(body)});
  for(const read of ['/examples?room=sequence-demo',path,path+'?have_replay=1']){
    assert.ok(choreRequestAllowed(read));
    assert.equal(choreRequestAllowed(read,post({})),false);
  }
  assert.ok(choreRequestAllowed('',post(choreLaunch)));
  assert.ok(choreRequestAllowed('/steps',post({task:CHORE_TASK})));
  assert.ok(choreRequestAllowed(path+'/cancel',post({})));
  for(const extra of [{room:'kitchen'},{task:'Pick up the cup'},{robot:'go2'},{controller:'vision'},{seed:42}]){
    assert.equal(choreRequestAllowed('',post({...choreLaunch,...extra})),false);
  }
  for(const other of ['/examples?room=kitchen',path+'/resume',path+'/camera/0',path+'?have_replay=2','/preview','/../other']){
    assert.equal(choreRequestAllowed(other),false);
    assert.equal(choreRequestAllowed(other,post({})),false);
  }
  assert.equal(choreRequestAllowed('/steps',post({task:'something else'})),false);
  assert.equal(choreRequestAllowed(path+'/cancel',post({id:'other'})),false);
});

test('hosted replays remain bound to the requested ID, room, task and robot',()=>{
  const id='c'.repeat(24);
  const recording={...choreLaunch,id,kind:'steps',status:'refine',progress:{stage:'revalidate',best:null},
    revalidation:{passed:0,total:3},steps:[{text:'First'},{text:'Second'}],
    frames:[{time:0,geoms:[],objects:[{asset:null,dimensions:[1,1,1]}]}]};
  verifyChoreResponse('/'+id,recording);
  const scene={name:'sequence-demo',surface:[0,0,1,1],height:.74,objects:[],regions:[],obstacles:[]};
  verifyChoreResponse('/examples?room=sequence-demo',{scene});
  verifyChoreResponse('/'+id,{...recording,hosted_scene:scene});
  assert.throws(()=>verifyChoreResponse('/'+id,{...recording,hosted_scene:{...scene,name:'kitchen'}}),/does not match/);
  verifyChoreResponse('/'+id+'?have_replay=1',{...recording,frames:[]});
  verifyChoreResponse('',{id,status:'refine'});
  for(const change of [{id:'e'.repeat(24)},{room:'workshop'},{robot:'go2'},{task:'other'},{kind:'push'},
    {controller:'vision'},{status:'done'},{frames:null},{steps:[null]},
    {frames:[{time:0,geoms:[],objects:[{asset:'unavailable'}]}]},
    {frames:[{time:0,geoms:[],objects:[{asset:null}]}]}]){
    assert.throws(()=>verifyChoreResponse('/'+id,{...recording,...change}),/does not match/);
  }
  assert.throws(()=>verifyChoreResponse('',{id:'wrong'}),/run link/);
  assert.throws(()=>verifyChoreResponse('/steps',{steps:[null]}),/plan/);
  assert.throws(()=>verifyChoreResponse('/examples?room=sequence-demo',{scene:{name:'kitchen'}}),/scene/);
});

test('a missing launch confirmation is distinct from an explicit rejection and never retried',async t=>{
  const replies=[new Response('{'),Response.json({error:'internal'},{status:500}),Response.json({error:'busy'},{status:409})];
  const calls=t.mock.method(globalThis,'fetch',async()=>replies.shift()!);
  const launch=()=>request('',{method:'POST',body:JSON.stringify(choreLaunch)});
  await assert.rejects(launch(),ServiceDown);
  await assert.rejects(launch(),ServiceDown);
  await assert.rejects(launch(),e=>e instanceof Error&&!(e instanceof ServiceDown)&&e.message==='busy');
  assert.equal(calls.mock.calls.length,3);
});

test('a dropped replay and a JSON gateway error reconnect to the same run without losing the recorded motion',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const frames=[{time:0},{time:1}];
  const run={id:'job',kind:'steps',progress:{stage:'revalidate'},status:'refine',frames};
  const reads:string[]=[];
  t.mock.method(globalThis,'fetch',async(path:string,options:RequestInit)=>{
    reads.push((options.method??'GET')+' '+path);
    switch(reads.length){
      case 1:return Response.json(run);
      case 2:return new Response(new ReadableStream({start(c){c.error(new TypeError('connection reset'));}}));
      case 3:return Response.json({error:'worker temporarily unavailable'},{status:503});
      case 4:return Response.json({...run,frames:[]});
      default:return Response.json({...run,status:'passed'});
    }
  });
  const events:unknown[]=[];
  const stop=watchDiscoveryRun('job',{
    onRun:(r,recovered)=>events.push([r.status,r.frames,recovered]),
    onDisconnect:()=>events.push('offline'),onError:message=>events.push(message),
  });
  t.after(stop);
  await setImmediate();
  for(const ms of [1200,1500,1500,1200,5000]){t.mock.timers.tick(ms);await setImmediate();}
  const path='GET /api/training/discovery/job';
  assert.deepEqual(reads,[path,...Array(4).fill(path+'?have_replay=1')]);
  assert.deepEqual(events,[['refine',frames,false],'offline','offline',['refine',frames,true],['passed',frames,false]]);
});

test('a saved Chore survives JSON 500s, backs off, and reconnects once when the network returns',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const online=new EventTarget();
  const old=Object.getOwnPropertyDescriptor(globalThis,'window');
  Object.defineProperty(globalThis,'window',{configurable:true,value:online});
  t.after(()=>{if(old)Object.defineProperty(globalThis,'window',old);else Reflect.deleteProperty(globalThis,'window');});
  const id='b'.repeat(24),methods:string[]=[],events:string[]=[];
  t.mock.method(globalThis,'fetch',async(path:string,options:RequestInit)=>{
    methods.push((options.method??'GET')+' '+path);
    return methods.length<=3?Response.json({error:'temporarily down'},{status:500}):Response.json({id,status:'passed'});
  });
  const stop=watchDiscoveryRun(id,{onRun:(_,recovered)=>events.push(recovered?'recovered':'run'),
    onDisconnect:()=>events.push('lost'),onError:assert.fail});
  t.after(stop);
  await setImmediate();
  for(const ms of [1500,1500,1500]){t.mock.timers.tick(ms);await setImmediate();}
  assert.deepEqual(events,['lost','lost','lost']);
  online.dispatchEvent(new Event('online'));await setImmediate();
  online.dispatchEvent(new Event('online'));t.mock.timers.tick(60000);await setImmediate();
  assert.deepEqual(events,['lost','lost','lost','recovered']);
  assert.deepEqual(methods,Array(4).fill('GET /api/training/discovery/'+id));
});

test('a missing run ends reconnect attempts and reports the server error',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  let calls=0;
  t.mock.method(globalThis,'fetch',async()=>{
    if(++calls===1)throw new TypeError('disconnected');
    return Response.json({error:'Run no longer available'},{status:404});
  });
  const events:string[]=[];
  const stop=watchDiscoveryRun('job',{
    onRun:()=>events.push('run'),onDisconnect:()=>events.push('offline'),onError:m=>events.push(m),
  });
  t.after(stop);
  await setImmediate();
  t.mock.timers.tick(1500);await setImmediate();
  t.mock.timers.tick(5000);await setImmediate();
  assert.deepEqual(events,['offline','Run no longer available']);
  assert.equal(calls,2);
});

test('switching away cancels a queued retry and an interrupted launch is never repeated',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const calls:string[]=[];
  t.mock.method(globalThis,'fetch',async(_:string,options:RequestInit)=>{
    calls.push(options.method??'GET');
    return Response.json({error:'Gateway unavailable'},{status:502});
  });
  const stop=watchDiscoveryRun('job',{onRun:assert.fail,onDisconnect:()=>{},onError:assert.fail});
  await setImmediate();
  stop();
  await assert.rejects(request('',{method:'POST'}),/Gateway unavailable/);
  t.mock.timers.tick(5000);await setImmediate();
  assert.deepEqual(calls,['GET','POST']);
});
