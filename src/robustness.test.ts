import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import {
  canImportReplay, canResumeExperiment, checkReport, checkTrial, defaultAssetIds, destinationsAfterRemove,
  experimentConfig, experimentId, experimentKeys, followExperiment, postExperiment, restoreAssetSelection, trialPath,
} from './robustness';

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
