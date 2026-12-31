import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import {
  canImportReplay, canResumeExperiment, checkReport, checkTrial, defaultAssetIds, destinationsAfterRemove,
  experimentConfig, experimentId, experimentKeys, followExperiment, postExperiment, restoreAssetSelection, trialPath,
  experimentHeading, forgetStart, pendingExperiment, recoverExperiment, startExperiment, storageLimitReached,
} from './robustness';

test('a completed campaign without any valid layouts is distinct from a completed trial',()=>{
  const empty={id:'a'.repeat(32),status:'completed',generationExhausted:1,results:[]};
  assert.equal(experimentHeading(empty),'No valid layouts');
  assert.equal(experimentHeading({...empty,status:'running'}),'running');
  assert.equal(experimentHeading({...empty,results:[{scenario:1,task:'cup',robot:'stretch',status:'partial'}]}),'completed');
  assert.equal(experimentHeading({...empty,errorCode:'storage_limit'}),'Storage limit reached');
});

test('resume is available only for recoverable experiment states', () => {
  const base = {id:'a'.repeat(32),status:'error',results:[]};
  for(const status of ['interrupted','cancelled','error','failed']){
    assert.ok(canResumeExperiment({...base,status}));
  }
  for(const status of ['running','queued','completed','cancelling']){
    assert.equal(canResumeExperiment({...base,status}),false);
  }
  for(const limit of [{resumable:false},{errorCode:'storage_limit'},{error:'Experiment storage limit reached'}]){
    assert.equal(canResumeExperiment({...base,...limit}),false);
  }
});

test('restored regions must be well formed and belong to the current room and scene', () => {
  const surface={id:'a',kind:'table',height:1,bounds:[0,0,1,1],reviewed:false};
  const defaults={environmentRevision:'rev',tasks:['cup'],robots:['g1'],surfaces:[surface],
    assets:[],source:{revision:1,replacements:[]},targetIds:{},destinationIds:{}};
  const saved={...defaults,surfaces:[{...surface,reviewed:true}],assets:['obsolete'],source:{revision:1}};
  const current=experimentConfig(defaults,saved);
  assert.equal(current.surfaces[0].reviewed,true);
  assert.equal(current.source,defaults.source);
  assert.equal(current.assets,defaults.assets);
  for(const change of [{surfaces:[null]},{surfaces:[{...surface,bounds:[1]}]},{tasks:['unknown']},
    {source:{revision:2}},{environmentRevision:'other'}]){
    assert.equal(experimentConfig(defaults,{...saved,...change}),defaults);
  }
  assert.throws(()=>experimentConfig({...defaults,surfaces:null},saved),/invalid experiment settings/);
});

test('removing a destination reassigns each task to a surviving surface of its kind', () => {
  const surfaces = [
    { id: 'counter_2', kind: 'counter' },
    { id: 'sink_1', kind: 'sink' },
    { id: 'table_1', kind: 'table' },
  ];
  const next = destinationsAfterRemove(
    { bowl: 'sink_1', cup: 'table_1', plate: 'counter_1' },
    surfaces,
    'counter_1',
  );
  assert.equal(next.plate, 'counter_2');
  assert.equal(next.bowl, 'sink_1');
  assert.equal(next.cup, 'table_1');
});

test('removing the last surface of a kind clears that destination', () => {
  const next = destinationsAfterRemove(
    { bowl: 'sink_1', cup: 'table_1', plate: 'counter_1' },
    [{ id: 'table_1', kind: 'table' }],
    'sink_1',
  );
  assert.equal(next.bowl, null);
  assert.equal(next.cup, 'table_1');
  assert.equal(next.plate, 'counter_1');
});

test('default asset selection matches the backend bowl/cup/plate/mug/spoon pool', () => {
  const ids = defaultAssetIds([
    { id: 'bowl-a', category: 'bowl' },
    { id: 'book', category: 'book' },
    { id: 'spoon-a', category: 'spoon' },
    { id: 'mug-a', category: 'mug' },
  ]);
  assert.deepEqual(ids, ['bowl-a', 'spoon-a', 'mug-a']);
  assert.ok(!ids.includes('book'));
});

test('restoring config drops unavailable asset IDs and reports missing task coverage', () => {
  const assets = [
    { id: 'bowl-a', category: 'bowl' },
    { id: 'cup-a', category: 'cup' },
  ];
  const restored = restoreAssetSelection(
    ['bowl-a', 'gone-plate', 'cup-a'],
    assets,
    ['bowl', 'cup', 'plate'],
  );
  assert.deepEqual(restored.assetIds, ['bowl-a', 'cup-a']);
  assert.deepEqual(restored.removed, ['gone-plate']);
  assert.deepEqual(restored.missingTasks, ['plate']);
});

test('restoring config falls back to defaults when every saved ID is gone', () => {
  const assets = [
    { id: 'bowl-a', category: 'bowl' },
    { id: 'book', category: 'book' },
    { id: 'spoon-a', category: 'spoon' },
  ];
  const restored = restoreAssetSelection(['retired'], assets, ['bowl']);
  assert.deepEqual(restored.assetIds, ['bowl-a', 'spoon-a']);
  assert.deepEqual(restored.removed, ['retired']);
  assert.deepEqual(restored.missingTasks, []);
});

test('import replay stays blocked while Robustness owns the scene', () => {
  assert.equal(canImportReplay(true), false);
  assert.equal(canImportReplay(false), true);
});

const id = 'a'.repeat(32);
const trial = { scenario: 7, task: 'bowl', robot: 'stretch', status: 'completed' };

function useStorage(t:TestContext){
  const original=Object.getOwnPropertyDescriptor(globalThis,'navigator');
  const locks={request:(_key:string,_options:unknown,claim:()=>unknown)=>claim()};
  Object.defineProperty(globalThis,'navigator',{value:{locks},configurable:true});
  t.after(()=>{if(original)Object.defineProperty(globalThis,'navigator',original);else Reflect.deleteProperty(globalThis,'navigator')});
  const previous=Object.getOwnPropertyDescriptor(globalThis,'localStorage');
  const entries=new Map<string,string>();
  const storage={
    getItem:(key:string)=>entries.get(key)??null,
    setItem:(key:string,value:string)=>{entries.set(key,value)},
    removeItem:(key:string)=>{entries.delete(key)},
  };
  Object.defineProperty(globalThis,'localStorage',{value:storage,configurable:true});
  t.after(()=>{if(previous)Object.defineProperty(globalThis,'localStorage',previous);else Reflect.deleteProperty(globalThis,'localStorage')});
  return storage;
}

test('missing or denied Web Locks leave existing hosted experiment receipts intact',async t=>{
  const storage=useStorage(t),key=experimentKeys('owner').run,signal=new AbortController().signal;
  const fetch=t.mock.method(globalThis,'fetch',async()=>Response.json({id,status:'completed'}));
  storage.setItem(key,id);
  for(const locks of [undefined,{request(){throw new DOMException('Blocked','SecurityError')}}]){
    Object.defineProperty(globalThis,'navigator',{value:{locks},configurable:true});
    await assert.rejects(startExperiment(key,id,{},signal,true),/Web Locks/);
    assert.equal(storage.getItem(key),id);
    assert.equal(pendingExperiment(key),'');
  }
  assert.equal(fetch.mock.calls.length,0);
  const receipt='b'.repeat(32);
  storage.setItem(key+':pending',receipt);
  assert.equal((await recoverExperiment(key,receipt,signal)).id,id);
  assert.equal(fetch.mock.calls.length,1);
});

test('a hosted start saves a separate owner-scoped request key before POST and recovers by GET only',async t=>{
  const storage=useStorage(t),key=experimentKeys('a').run,signal=new AbortController().signal;
  const config={seed:5},calls:string[]=[];
  let requestId='',storedAtStart='',otherOwner='';
  t.mock.method(globalThis,'fetch',async(path:string,options:RequestInit)=>{
    calls.push((options.method??'GET')+' '+path);
    if(options.method==='POST'){
      requestId=JSON.parse(String(options.body)).clientRequestId;
      storedAtStart=pendingExperiment(key);
      otherOwner=pendingExperiment(experimentKeys('b').run);
      throw new TypeError('Lost acknowledgement');
    }
    return Response.json({id,status:'completed'});
  });
  assert.deepEqual(await startExperiment(key,'',config,signal,true),{pending:requestId});
  assert.match(requestId,/^[a-f0-9]{32}$/);
  assert.equal(storedAtStart,requestId);
  assert.equal(otherOwner,'');
  assert.deepEqual(config,{seed:5});
  assert.deepEqual(await startExperiment(key,'',config,signal,true),{pending:requestId});
  assert.deepEqual(await recoverExperiment(key,requestId,signal),{id});
  assert.equal(pendingExperiment(key),'');
  assert.equal(storage.getItem(key),id);
  assert.equal('id' in await startExperiment(key,'',config,signal,true),true);
  assert.deepEqual(calls,['POST /api/experiments','GET /api/experiments/requests/'+requestId]);
});

test('a busy worker keeps its explanation and receipt until the new run can be confirmed',async t=>{
  const storage=useStorage(t),key=experimentKeys('visitor').run,signal=new AbortController().signal;
  const previous='b'.repeat(32),reason='An experiment is already running';
  storage.setItem(key,previous);
  const methods:string[]=[];
  t.mock.method(globalThis,'fetch',async(_path:string,options:RequestInit)=>{
    methods.push(options.method??'GET');
    if(methods.length===1)return Response.json({error:reason},{status:503});
    if(methods.length===2)return Response.json({error:'Experiment request not found'},{status:404});
    return Response.json({id,status:'running'});
  });
  const launch=await startExperiment(key,previous,{seed:42},signal,true);
  assert.ok('pending' in launch);
  assert.equal(launch.notice,reason);
  await assert.rejects(recoverExperiment(key,launch.pending,signal),/request not found/);
  assert.equal(storage.getItem(key),previous);
  assert.equal(pendingExperiment(key),launch.pending);
  assert.deepEqual(await recoverExperiment(key,launch.pending,signal),{id});
  assert.equal(storage.getItem(key),id);
  assert.equal(pendingExperiment(key),'');
  assert.deepEqual(methods,['POST','GET','GET']);
});

test('missing or invalid lookups retain the receipt until an explicit new start',async t=>{
  const storage=useStorage(t),key=experimentKeys('a').run,signal=new AbortController().signal;
  const prior='b'.repeat(32);
  storage.setItem(key,prior);
  const replies=[new Response('{'),Response.json({error:'Not found'},{status:404}),Response.json({id:'bad',status:'running'}),
    Response.json({id,status:'completed'})];
  const keys:string[]=[];
  t.mock.method(globalThis,'fetch',async(_path:string,options:RequestInit)=>{
    if(options.method==='POST')keys.push(JSON.parse(String(options.body)).clientRequestId);
    return replies.shift()!;
  });
  await startExperiment(key,prior,{},signal,true);
  await assert.rejects(recoverExperiment(key,keys[0],signal),/Not found/);
  await assert.rejects(recoverExperiment(key,keys[0],signal),/did not confirm/);
  assert.equal(pendingExperiment(key),keys[0]);
  assert.equal(storage.getItem(key),prior);
  forgetStart(key,keys[0]);
  assert.deepEqual(await startExperiment(key,prior,{},signal,true),{id});
  assert.equal(keys.length,2);
  assert.notEqual(keys[0],keys[1]);
});

test('definitive rejection clears the receipt and unavailable storage blocks hosted submission only',async t=>{
  const storage=useStorage(t),key=experimentKeys('a').run,signal=new AbortController().signal;
  const calls:unknown[]=[];
  t.mock.method(globalThis,'fetch',async(_path:string,options:RequestInit)=>{
    calls.push(JSON.parse(String(options.body)));
    return calls.length===1?Response.json({error:'Invalid layout'},{status:400}):Response.json({id});
  });
  await assert.rejects(startExperiment(key,'',{},signal,true),/Invalid layout/);
  assert.equal(pendingExperiment(key),'');
  t.mock.method(storage,'setItem',()=>{throw new Error('Quota exceeded')});
  await assert.rejects(startExperiment(key,'',{},signal,true),/recovery key/);
  await startExperiment(experimentKeys().run,'',{seed:7},signal,false);
  assert.equal(calls.length,2);
  assert.deepEqual(calls[1],{seed:7});
});

test('late lookups cannot clear or replace a newer receipt and aborting a launch preserves recovery',async t=>{
  const storage=useStorage(t),key=experimentKeys('a').run;
  const abort=new AbortController();
  const newer='f'.repeat(32);
  t.mock.method(globalThis,'fetch',async(_path:string,options:RequestInit)=>{
    if(options.method==='POST'){
      abort.abort();
      throw abort.signal.reason;
    }
    storage.setItem(key+':pending',newer);
    return Response.json({id,status:'running'});
  });
  await assert.rejects(startExperiment(key,'',{},abort.signal,true),{name:'AbortError'});
  const requestId=pendingExperiment(key);
  assert.match(requestId,/^[0-9a-f]{32}$/);
  await recoverExperiment(key,requestId,new AbortController().signal);
  assert.equal(storage.getItem(key),null);
  assert.equal(pendingExperiment(key),newer);
});

test('a storage-limited report retains its recorded trials and cannot resume',()=>{
  const report=checkReport({id,status:'error',resumable:false,errorCode:'storage_limit',results:[trial],total:8},id);
  assert.ok(storageLimitReached(report));
  assert.equal(canResumeExperiment(report),false);
  assert.equal(trialPath(report.id,report.results[0]),'/api/experiments/'+id+'/trial-0007-bowl-stretch');
});

test('hosted visitors have separate run and configuration keys, and local saves keep their keys', () => {
  const local = experimentKeys();
  assert.deepEqual(local, { run: 'morpheus-experiment', config: 'morpheus-experiment-config' });
  const first = experimentKeys('visitor-one');
  const second = experimentKeys('visitor-two');
  assert.equal(new Set([...Object.values(local), ...Object.values(first), ...Object.values(second)]).size, 6);
  assert.deepEqual(experimentKeys('visitor-one'), first);
  assert.equal(experimentId(id), id);
  for (const invalid of [null, 'defaults', '../preview', id + '/resume', id.slice(1), 'A'.repeat(32)]) {
    assert.equal(experimentId(invalid), '');
  }
});

test('reopening only reads the saved run and stops on interruption until an explicit resume', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const requests: string[] = [];
  const states: string[] = [];
  t.mock.method(globalThis, 'fetch', async (path: string, options: RequestInit) => {
    requests.push((options.method ?? 'GET') + ' ' + path);
    return Response.json({ id, status: requests.length === 1 ? 'running' : 'interrupted', results: [] });
  });
  const stop = followExperiment(id, report => states.push(report.status), assert.fail);
  t.after(stop);
  await setImmediate();
  t.mock.timers.tick(1500);
  await setImmediate();
  t.mock.timers.tick(5000);
  await setImmediate();
  assert.deepEqual(states, ['running', 'interrupted']);
  assert.deepEqual(requests, Array(2).fill('GET /api/experiments/' + id));
});

test('a lost worker can reconnect to the saved run without resubmitting work', async t => {
  const events: string[] = [];
  const reads: string[] = [];
  t.mock.method(globalThis, 'fetch', async (path: string, options: RequestInit) => {
    reads.push((options.method ?? 'GET') + ' ' + path);
    return reads.length === 1
      ? Response.json({ error: 'Worker unavailable' }, { status: 503 })
      : Response.json({ id, status: 'completed', results: [trial] });
  });
  const connect = () => followExperiment(id, r => events.push(r.status), error => events.push(error));
  const stop = connect();
  await setImmediate();
  stop();
  t.after(connect());
  await setImmediate();
  assert.deepEqual(events, ['Worker unavailable', 'completed']);
  assert.deepEqual(reads, Array(2).fill('GET /api/experiments/' + id));
});

test('an old visitor response cannot publish after cleanup, and matching IDs are mandatory', async t => {
  let respond!: (response: Response) => void;
  t.mock.method(globalThis, 'fetch', () => new Promise<Response>(resolve => { respond = resolve; }));
  const events: string[] = [];
  const stop = followExperiment(id, r => events.push(r.status), reason => events.push(reason));
  stop();
  respond(Response.json({ id, status: 'completed', results: [trial] }));
  await setImmediate();
  assert.deepEqual(events, []);
  assert.throws(() => checkReport({ id: 'b'.repeat(32), status: 'completed', results: [] }, id));
  assert.throws(() => checkReport({ id, status: 'running' }, id));
  assert.throws(() => checkReport({ id, status: 'completed', results: [{ ...trial, task: '../export' }] }, id));
});

test('explicit preview, start and controls use JSON and never retry a failed POST', async t => {
  const requests: unknown[] = [];
  t.mock.method(globalThis, 'fetch', async (path: string, options: RequestInit) => {
    requests.push([path, options.method, new Headers(options.headers).get('content-type'), options.body]);
    if (path.endsWith('/resume')) throw new TypeError('Lost connection');
    return Response.json({ id });
  });
  await postExperiment('/preview', { seed: 4 });
  await postExperiment('', { seed: 4 });
  await postExperiment('/' + id + '/cancel');
  await assert.rejects(postExperiment('/' + id + '/resume'), /Lost connection/);
  const prefix = '/api/experiments';
  assert.deepEqual(requests, [
    [prefix + '/preview', 'POST', 'application/json', '{"seed":4}'],
    [prefix, 'POST', 'application/json', '{"seed":4}'],
    [prefix + '/' + id + '/cancel', 'POST', 'application/json', '{}'],
    [prefix + '/' + id + '/resume', 'POST', 'application/json', '{}'],
  ]);
});

test('replay must match the selected scenario, task, robot and outcome', () => {
  const artifact = {
    trial: { ...trial, envelope: { replay: { robot: trial.robot } } },
    scenario: { index: trial.scenario, objects: [] },
  };
  assert.equal(trialPath(id, trial), '/api/experiments/' + id + '/trial-0007-bowl-stretch');
  assert.equal(checkTrial(artifact, trial), artifact);
  for (const mismatch of [{ scenario: 2 }, { task: 'cup' }, { robot: 'go2' }, { status: 'failed' }]) {
    assert.throws(() => checkTrial(artifact, { ...trial, ...mismatch }));
  }
  assert.throws(() => checkTrial({ ...artifact, scenario: { index: 8, objects: [] } }, trial));
  assert.throws(() => trialPath(id, { ...trial, scenario: 1.5 }));
});

test('a timed-out start warns that work may already exist and never posts a second time', async t => {
  const deadlines: number[] = [];
  t.mock.method(AbortSignal, 'timeout', (ms: number) => {
    deadlines.push(ms);
    return AbortSignal.abort(new DOMException('Timed out', 'TimeoutError'));
  });
  let attempts = 0;
  t.mock.method(globalThis, 'fetch', async (_path: string, options: RequestInit) => {
    attempts++;
    options.signal?.throwIfAborted();
    assert.fail('Expected a bounded request');
  });
  await assert.rejects(postExperiment('', { seed: 5 }), /may already be running/);
  assert.deepEqual(deadlines, [60000]);
  assert.equal(attempts, 1);
});
