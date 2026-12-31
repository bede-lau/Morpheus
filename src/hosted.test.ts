import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { discoveryLocation, discoveryUrl, type Run } from './discovery-player';
import {
  CHORE_TASK, HOSTED, LOCAL_CHORE, LOCAL_VIEW_INFO, apiHeaders, choreHref, choreLaunch,
  hostedBuild, hostedChoreLocation, isChoreRunId, localVisitor, ownerNamespace, supportsHostedChore, type LocalView,
} from './hosted';
import { readRecent, saveRecent } from './ui/recent';
import { workerStatus } from './use-worker';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('hostedBuild marks only explicit hosted builds', () => {
  assert.equal(hostedBuild(undefined), false);
  assert.equal(hostedBuild({}), false);
  assert.equal(hostedBuild({ VITE_MORPHEUS_VERCEL: '1' }), true);
  assert.equal(hostedBuild({ VITE_MORPHEUS_HOSTED: '1' }), true);
  assert.equal(hostedBuild({ VITE_MORPHEUS_HOSTED: '0', VITE_MORPHEUS_VERCEL: '0' }), false);
  assert.equal(HOSTED, false, 'unmarked test build must keep local views enabled');
});

test('every local-only view has a handoff with a verified setup guide', () => {
  const kinds: LocalView[] = ['train', 'discover', 'vision', 'crossing'];
  for (const kind of kinds) {
    const info = LOCAL_VIEW_INFO[kind];
    assert.ok(info.title && info.blurb, kind);
    const match = /^https:\/\/github\.com\/bede-lau\/Morpheus\/blob\/main\/(docs\/[^#]+)$/.exec(info.guide);
    assert.ok(match, `${kind} guide must link a repo doc: ${info.guide}`);
    assert.ok(existsSync(join(root, match![1])), `${kind} guide target missing: ${match![1]}`);
  }
  assert.equal('so101' in LOCAL_VIEW_INFO, false);
  assert.equal(LOCAL_VIEW_INFO.vision.guide, LOCAL_VIEW_INFO.crossing.guide);
});

test('the local fallback opens the documented tabletop chore as an unsubmitted draft', () => {
  const path = 'docs/DISCOVER_ROOM_CHORE.md';
  assert.equal(LOCAL_CHORE.guide, 'https://github.com/bede-lau/Morpheus/blob/main/' + path);
  const guide = readFileSync(join(root, path), 'utf8');
  const local = new URL(LOCAL_CHORE.url);
  assert.equal(local.origin, 'http://127.0.0.1:5197');
  assert.equal(local.pathname, '/');
  assert.deepEqual(discoveryLocation(local.search), { room: 'sequence-demo', run: undefined });
  assert.equal(local.searchParams.get('view'), 'discover');
  assert.equal(CHORE_TASK, 'Pick up the blue mug, place it beside the sink, then bring the sponge to the table.');
  assert.equal(local.searchParams.get('task'), CHORE_TASK);
  assert.ok(guide.includes('> ' + local.searchParams.get('task')));
  local.searchParams.delete('task');
  assert.ok(guide.includes(local.href));
  assert.match(LOCAL_VIEW_INFO.discover.blurb, /local G1 simulator/);
  assert.match(LOCAL_VIEW_INFO.discover.blurb, /Kitchen lacks the blue mug/);
});

const origin = 'https://app.example';
const run = 'ab12'.repeat(6);

test('hosted Chore accepts the fixed G1 request and unambiguous saved links only', () => {
  assert.deepEqual(choreLaunch, { room: 'sequence-demo', task: CHORE_TASK, controller: 'steps', robot: 'g1' });
  assert.equal(choreHref, discoveryUrl('sequence-demo'));
  assert.ok(supportsHostedChore('?view=discover'));
  assert.ok(supportsHostedChore('?' + new URLSearchParams(choreLaunch)));
  const saved = new URL(discoveryUrl('sequence-demo', run), origin).search;
  assert.ok(supportsHostedChore(saved));
  assert.deepEqual(hostedChoreLocation(saved), { room: 'sequence-demo', run });
  for (const query of ['room=kitchen', 'task=another', 'robot=go2', 'controller=vision',
    'room=sequence-demo&room=sequence-demo', 'run=' + run]) {
    const search = '?run=' + run + '&' + query;
    assert.equal(supportsHostedChore(search), false, query);
    assert.equal(hostedChoreLocation(search).run, undefined);
  }
  assert.equal(isChoreRunId([run]), false);
  for (const id of ['', run.slice(1), run + '0', run.toUpperCase(), '../' + run]) {
    const search = '?run=' + encodeURIComponent(id);
    assert.equal(supportsHostedChore(search), false);
    assert.equal(hostedChoreLocation(search).run, undefined);
  }
});

test('only same-origin hosted experiment requests opt in to the worker', () => {
  const id = 'a'.repeat(32);
  for (const suffix of ['', '/defaults', '/preview', '/' + id, ...['cancel', 'resume', 'csv', 'export',
    'trial-0001-cup-g1'].map(action => '/' + id + '/' + action)]) {
    const url = new URL('/api/experiments' + suffix + '?v=1', origin);
    const input = new Headers({ Accept: 'text/plain', 'X-Trace': 'keep' });
    const headers = apiHeaders(url, origin, true, 'owner', input,
      { accept: 'application/json', 'x-morpheus-visitor': 'stale', 'x-morpheus-worker': '0' });
    assert.equal(headers.get('X-Morpheus-Worker'), '1', suffix);
    assert.equal(headers.get('X-Morpheus-Visitor'), 'owner');
    assert.equal(headers.get('X-Trace'), 'keep');
    assert.equal(headers.get('Accept'), 'application/json');
    assert.equal(input.get('Accept'), 'text/plain');
    const local = apiHeaders(url, origin, false, 'owner');
    assert.equal(local.has('X-Morpheus-Worker'), false);
    assert.equal(local.get('X-Morpheus-Visitor'), 'owner');
  }
  for (const path of ['/api/experiments-old', '/api/experiments2', '/api/training/discovery',
    '/api/workers/status', '/experiments', 'https://other.example/api/experiments']) {
    const headers = apiHeaders(new URL(path, origin), origin, true, 'owner');
    assert.equal(headers.has('X-Morpheus-Worker'), false, path);
    assert.equal(headers.has('X-Morpheus-Visitor'), path.startsWith('/api/'), path);
  }
});

test('worker availability requires two boolean flags and honors each independently', async t => {
  const signal = new AbortController().signal;
  let data: unknown = { discovery: true, experiments: false };
  const request = t.mock.method(globalThis, 'fetch', async () => Response.json(data));
  assert.equal(await workerStatus('discovery', signal), 'ready');
  assert.equal(await workerStatus('experiments', signal), 'unavailable');
  assert.deepEqual(request.mock.calls[0].arguments, ['/api/workers/status', { signal, cache: 'no-store', redirect: 'error' }]);
  data = { discovery: false, experiments: true };
  assert.equal(await workerStatus('discovery', signal), 'unavailable');
  assert.equal(await workerStatus('experiments', signal), 'ready');
  for (const invalid of [null, { discovery: true }, { experiments: true },
    { discovery: 1, experiments: true }, { discovery: true, experiments: 'false' }]) {
    data = invalid;
    assert.equal(await workerStatus('discovery', signal), 'offline');
    assert.equal(await workerStatus('experiments', signal), 'offline');
  }
});

test('worker status fails closed on HTTP, JSON, transport and abort errors', async t => {
  const signal = new AbortController().signal;
  const available = { discovery: true, experiments: true };
  const request = t.mock.method(globalThis, 'fetch', async (_url: string, init: RequestInit) => {
    init.signal?.throwIfAborted();
    return Response.json(available);
  });
  request.mock.mockImplementationOnce(async () => Response.json(available, { status: 503 }));
  request.mock.mockImplementationOnce(async () => new Response('invalid JSON'), 1);
  request.mock.mockImplementationOnce(async () => { throw new TypeError('offline'); }, 2);
  for (let i = 0; i < 3; i++) assert.equal(await workerStatus('discovery', signal), 'offline');
  assert.equal(await workerStatus('experiments', AbortSignal.abort()), 'offline');
});

test('first hosted visits share one visitor and existing saves need no lock or write', async t => {
  const key = 'morpheus-visitor-v1';
  let stored = '', writes = 0;
  const requests: string[] = [];
  for (const name of ['localStorage', 'navigator']) {
    const prior = Object.getOwnPropertyDescriptor(globalThis, name);
    t.after(() => {
      if (prior) Object.defineProperty(globalThis, name, prior);
      else Reflect.deleteProperty(globalThis, name);
    });
  }
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: (name: string) => name === key ? stored : null,
    setItem: (name: string, id: string) => { if (name === key) { stored = id; writes++; } },
  } });
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { locks: {
    request: async (name: string, enter: () => string) => {
      requests.push(name);
      await Promise.resolve(); // Both tabs read empty storage before either enters.
      return enter();
    },
  } } });
  const [a, b] = await Promise.all([localVisitor(true), localVisitor(true)]);
  assert.match(a, /^[0-9a-f]{64}$/);
  assert.deepEqual([a, b, writes, requests], [stored, stored, 1, [key, key]]);
  assert.equal(await localVisitor(true), a);
  assert.deepEqual([writes, requests.length], [1, 2]);
  stored = '';
  assert.equal(await localVisitor(false), stored);
  assert.deepEqual([writes, requests.length], [2, 2]);
  stored = '';
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
    get locks() { throw new DOMException('Denied', 'SecurityError'); },
  } });
  assert.equal(await localVisitor(true), stored);
  assert.equal(writes, 3);
});

test('opaque owner namespaces isolate hosted Chore history from other visitors and local runs', async t => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const store = new Map<string, string>();
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, value),
  } });
  t.after(() => {
    if (prior) Object.defineProperty(globalThis, 'localStorage', prior);
    else Reflect.deleteProperty(globalThis, 'localStorage');
  });
  const visitor = 'a'.repeat(64);
  const owner = await ownerNamespace(visitor);
  const other = await ownerNamespace('b'.repeat(64));
  assert.match(owner, /^[a-f0-9]{64}$/);
  assert.notEqual(owner, visitor);
  assert.equal(owner, await ownerNamespace(visitor));
  assert.notEqual(owner, other);
  const result: Run = { ...choreLaunch, id: run, status: 'passed', frames: [],
    progress: { trial: 1, budget: 1, stage: 'done', best: null }, revalidation: { passed: 3, total: 3 } };
  const local = saveRecent({ ...result, room: 'kitchen', task: 'Pick up the cup' });
  assert.deepEqual(readRecent(owner), []);
  const saved = saveRecent(result, owner);
  assert.equal(saved[0].id, run);
  assert.deepEqual(readRecent(other), []);
  saveRecent({ ...result, id: 'b'.repeat(24) }, other);
  saveRecent({ ...result, id: 'c'.repeat(24), room: 'kitchen' }, owner);
  assert.deepEqual(readRecent(owner), saved);
  saveRecent({ ...result, id: 'd'.repeat(24), task: 'Another task' }, owner);
  assert.deepEqual(readRecent(owner), saved);
  assert.deepEqual(readRecent(), local);
  assert.ok([...store.keys()].every(key => !key.includes(visitor)));
});
