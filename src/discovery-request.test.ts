import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { choreRequestAllowed, lastChoreLaunch, launchChore, recoverChore, request, ServiceDown, UnconfirmedChore, verifyChoreResponse, watchDiscoveryRun } from './discovery-request';
import { CHORE_TASK, choreLaunch } from './hosted';

test('hosted Chore accepts only scene, plan, explicit G1 launch, replay and cancel',()=>{
  const path='/'+ '1'.repeat(24);
  const post=(body:unknown)=>({method:'POST',body:JSON.stringify(body)});
  for(const read of ['/examples?room=sequence-demo',path,path+'?have_replay=1']){
    assert.ok(choreRequestAllowed(read));
    assert.equal(choreRequestAllowed(read,post({})),false);
  }
  assert.ok(choreRequestAllowed('',post(choreLaunch)));
  const key='a'.repeat(32);
  assert.ok(choreRequestAllowed('',post({...choreLaunch,clientRequestId:key})));
  assert.ok(choreRequestAllowed('/requests/'+key));
  assert.equal(choreRequestAllowed('/requests/'+key,post({})),false);
  assert.equal(choreRequestAllowed('',post({...choreLaunch,clientRequestId:key,room:'kitchen'})),false);
  assert.equal(choreRequestAllowed('',post({...choreLaunch,clientRequestId:key,seed:1})),false);
  for(const clientRequestId of [null,[key],key.slice(1),key+'1',key.toUpperCase(),key+'?x=1','../'+key]){
    assert.equal(choreRequestAllowed('',post({...choreLaunch,clientRequestId})),false);
    if(!Array.isArray(clientRequestId))assert.equal(choreRequestAllowed('/requests/'+clientRequestId),false);
  }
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
  const receipt='/requests/'+'a'.repeat(32);
  for(const status of ['refine','passed','failed'])verifyChoreResponse(receipt,{id,status});
  for(const data of [{id},{id:'bad',status:'passed'},{id,status:'done'},{id,status:['passed']}]){
    assert.throws(()=>verifyChoreResponse(receipt,data),/confirm/);
  }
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

function useStorage(t:TestContext,browser:object={locks:{request:(_key:string,start:()=>Promise<unknown>)=>start()}}){
  const previous=Object.getOwnPropertyDescriptor(globalThis,'navigator');
  Object.defineProperty(globalThis,'navigator',{configurable:true,value:browser});
  t.after(()=>{if(previous)Object.defineProperty(globalThis,'navigator',previous);else Reflect.deleteProperty(globalThis,'navigator');});
  const storage=new Map<string,string>();
  const old=Object.getOwnPropertyDescriptor(globalThis,'localStorage');
  Object.defineProperty(globalThis,'localStorage',{configurable:true,value:{
    getItem:(key:string)=>storage.get(key)??null,setItem:(key:string,value:string)=>storage.set(key,value),
  }});
  t.after(()=>{if(old)Object.defineProperty(globalThis,'localStorage',old);else Reflect.deleteProperty(globalThis,'localStorage');});
}

test('a stale Chore tab follows a confirmed launch or warns about a newer lost reply without posting',async t=>{
  useStorage(t);
  const first={id:'1'.repeat(24)},next={id:'2'.repeat(24)};
  const lost=async()=>{throw new ServiceDown('Missing reply');};
  await launchChore('owner','',async()=>first);
  assert.equal(lastChoreLaunch('other'),'');
  assert.deepEqual(await launchChore('owner','',assert.fail),first);
  await assert.rejects(launchChore('owner',first.id,async()=>{throw new Error('Busy');}),/Busy/);
  assert.equal(lastChoreLaunch('owner'),first.id);
  await assert.rejects(launchChore('owner',first.id,lost),/Missing reply/);
  const pending=lastChoreLaunch('owner');
  assert.match(pending,/^[0-9a-f]{32}$/);
  await assert.rejects(launchChore('owner',first.id,assert.fail),/Another tab/);
  await assert.rejects(launchChore('owner',pending,lost),/Missing reply/);
  await assert.rejects(launchChore('owner',pending,assert.fail),/Another tab/);
  assert.deepEqual(await launchChore('owner',lastChoreLaunch('owner'),async()=>next),next);
  assert.equal(lastChoreLaunch('owner'),next.id);
});

test('an interrupted launch persists the key before posting and recovers by GET only',async t=>{
  useStorage(t);
  const id='a'.repeat(24),calls:string[]=[],signal=new AbortController().signal;
  let key='';
  t.mock.method(globalThis,'fetch',async(path:string,options:RequestInit)=>{
    calls.push((options.method??'GET')+' '+path);
    if(options.method==='POST'){
      key=JSON.parse(String(options.body)).clientRequestId;
      assert.match(key,/^[a-f0-9]{32}$/);
      assert.equal(lastChoreLaunch('owner'),key);
      assert.equal(lastChoreLaunch('other'),'');
      assert.deepEqual(JSON.parse(String(options.body)),{...choreLaunch,clientRequestId:key});
      throw new TypeError('Dropped reply');
    }
    if(calls.length===2)return Response.json({error:'Unknown'},{status:404});
    return Response.json({id,status:'passed'});
  });
  await assert.rejects(launchChore('owner',''),e=>e instanceof UnconfirmedChore&&e.requestId===key);
  await assert.rejects(recoverChore('owner','../'+key,signal),/Invalid/);
  await assert.rejects(recoverChore('owner',key,signal),/Unknown/);
  assert.equal(lastChoreLaunch('owner'),key);
  assert.equal(await recoverChore('owner',key,signal),id);
  assert.equal(lastChoreLaunch('owner'),id);
  const newer='e'.repeat(24);
  await launchChore('owner',id,async()=>({id:newer}));
  await recoverChore('owner',key,signal);
  assert.equal(lastChoreLaunch('owner'),newer);
  const read='GET /api/training/discovery/requests/'+key;
  assert.deepEqual(calls,['POST /api/training/discovery',read,read,read]);
});

test('a 408 preserves the launch receipt for read-only recovery',async t=>{
  useStorage(t);
  const id='f'.repeat(24);
  const calls=t.mock.method(globalThis,'fetch',async(_:string,options:RequestInit)=>options.method==='POST'
    ?Response.json({error:'Request timed out'},{status:408}):Response.json({id,status:'failed'}));
  await assert.rejects(launchChore('owner',''),UnconfirmedChore);
  const key=lastChoreLaunch('owner');
  assert.match(key,/^[0-9a-f]{32}$/);
  assert.equal(await recoverChore('owner',key,new AbortController().signal),id);
  assert.equal(calls.mock.calls.length,2);
});

test('a full or silently blocked store stops the launch and leaves the saved run accessible',async t=>{
  useStorage(t);
  const id='1'.repeat(24);
  await launchChore('owner','',async()=>({id}));
  const calls=t.mock.method(globalThis,'fetch',async()=>Response.json({id}));
  localStorage.setItem=()=>{throw new DOMException('Full','QuotaExceededError');};
  await assert.rejects(launchChore('owner',id),/Check browser storage/);
  localStorage.setItem=()=>{};
  await assert.rejects(launchChore('owner',id),/Check browser storage/);
  assert.equal(calls.mock.calls.length,0);
  assert.equal(lastChoreLaunch('owner'),id);
});

for(const mode of ['missing','denied','blocked getter']){
  test(`Web Locks ${mode} prevent Chore writes and POSTs but allow replay and receipt recovery`,async t=>{
    const denied=new DOMException('Storage blocked','SecurityError');
    useStorage(t,mode==='missing'?{}:mode==='denied'?{locks:{request:async()=>{throw denied;}}}:{get locks(){throw denied;}});
    const key='morpheus-chore-launch:locked',id='3'.repeat(24),receipt='4'.repeat(32);
    localStorage.setItem(key,receipt);
    const writes=t.mock.method(localStorage,'setItem');
    const calls:string[]=[];
    t.mock.method(globalThis,'fetch',async(path:string,options?:RequestInit)=>{
      calls.push((options?.method??'GET')+' '+path);
      return Response.json({id,status:'passed'});
    });
    await assert.rejects(launchChore('locked',receipt),/Open Morpheus directly.*allow site storage/);
    assert.equal(writes.mock.calls.length,0);
    assert.equal(lastChoreLaunch('locked'),receipt);
    assert.deepEqual(calls,[]);
    assert.equal(await recoverChore('locked',receipt,new AbortController().signal),id);
    assert.equal(lastChoreLaunch('locked'),id);
    await request('/'+id);
    assert.deepEqual(calls,['GET /api/training/discovery/requests/'+receipt,'GET /api/training/discovery/'+id]);
  });
}

test('a security error inside the Web Lock does not retry a submitted launch',async t=>{
  useStorage(t);
  const denied=new DOMException('Storage blocked','SecurityError');
  let posts=0;
  await assert.rejects(launchChore('locked','',async()=>{posts++;throw denied;}),error=>error===denied);
  assert.equal(posts,1);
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

test('manual retry reuses the nominal replay and cannot race the timer or a second click',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const id='b'.repeat(24), path='GET /api/training/discovery/'+id;
  const frames=[{time:0},{time:1}];
  const run={id,kind:'steps',status:'refine',progress:{stage:'revalidate'},frames};
  const reads:string[]=[], retries:(()=>void)[]=[], updates:unknown[]=[];
  t.mock.method(globalThis,'fetch',async(url:string,options:RequestInit)=>{
    reads.push((options.method??'GET')+' '+url);
    if(reads.length===2||reads.length===4)return Response.json({}, {status:503});
    return Response.json(reads.length===1?run:{...run,frames:[]});
  });
  const stop=watchDiscoveryRun(id,{
    onRun:(result,reconnected)=>updates.push([result.frames,reconnected]),
    onDisconnect:retry=>retries.push(retry),onError:assert.fail,
  });
  t.after(stop);
  await setImmediate();
  t.mock.timers.tick(1200);await setImmediate();
  assert.equal(typeof retries[0],'function');
  retries[0]();retries[0]();await setImmediate();
  assert.deepEqual(updates,[[frames,false],[frames,true]]);
  t.mock.timers.tick(1200);await setImmediate();
  assert.equal(retries.length,2);
  t.mock.timers.tick(300);await setImmediate();
  assert.deepEqual(reads,[path,...Array(3).fill(path+'?have_replay=1')]);
  stop();
  retries[1]();t.mock.timers.tick(60000);await setImmediate();
  assert.equal(reads.length,4);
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
